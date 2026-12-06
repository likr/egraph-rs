//! Spectral initialization, normalization, and Laplacian eigenpair bindings.

use egraph::core::{CoreError, CoreResult, Layout2d, LayoutGenerator as _, LayoutNd};
use egraph::linalg::{
    KorenSpectral, KorenSpectralConfig, LanczosEigen, RdMds, RdMdsConfig,
    normalize_layout_2d as linalg_normalize_layout_2d,
    per_axis_robust_normalize_layout_2d as linalg_per_axis_robust_normalize_layout_2d,
    reweight_edges_degree_penalty as linalg_reweight_edges_degree_penalty,
    robust_normalize_layout_2d as linalg_robust_normalize_layout_2d,
    select_maxmin_sp_pivots as linalg_select_maxmin_sp_pivots,
    smallest_sym_laplacian_eigenpairs_with_config as linalg_smallest_eigenpairs_with_config,
    symmetric_eigen_jacobi as linalg_symmetric_eigen_jacobi,
};
use egraph::neighborhood::{
    compute_diffusion_embedding as nb_compute_diffusion_embedding,
    compute_resistance_embedding as nb_compute_resistance_embedding,
    estimate_diffusion_time as nb_estimate_diffusion_time,
};
use numpy::ndarray::Array2;
use numpy::{PyArray1, PyArray2};
use pyo3::prelude::*;

use crate::array_extract::extract_f64_2d;
use crate::csr_graph::PyGraph;
use crate::errors::{core_error_to_py, dimension_mismatch_err, ffi_error_to_py, invalid_input_err};
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictU64, StrictUsize};
use crate::layout_buffers::{Layout2dInner, PyLayout2d};
use crate::layout_nd::PyLayoutNd;
use crate::pluggable_policies::PyLayoutNormalization;

pub(super) fn validate_koren_params(
    tol: f64,
    max_iterations: usize,
    target_std: Option<f64>,
) -> CoreResult<()> {
    if !tol.is_finite() {
        return Err(CoreError::non_finite("koren_spectral_init::tol"));
    }
    if tol <= 0.0 {
        return Err(CoreError::invalid_input("tol must be strictly positive"));
    }
    if max_iterations == 0 {
        return Err(CoreError::invalid_input("max_iterations must be >= 1"));
    }
    if let Some(t_std) = target_std {
        if !t_std.is_finite() {
            return Err(CoreError::non_finite("koren_spectral_init::target_std"));
        }
        if t_std <= 0.0 {
            return Err(CoreError::invalid_input(
                "target_std must be strictly positive",
            ));
        }
    }
    Ok(())
}

/// Select well-spaced shortest-path pivots via Core-First MaxMin BFS.
#[pyfunction]
#[pyo3(
    signature = (graph, num_pivots = StrictUsize(50), *, seed = StrictU64(42), min_degree = StrictUsize(2)),
    text_signature = "(graph, num_pivots=50, *, seed=42, min_degree=2)"
)]
fn select_maxmin_sp_pivots<'py>(
    py: Python<'py>,
    graph: &PyGraph,
    num_pivots: StrictUsize,
    seed: StrictU64,
    min_degree: StrictUsize,
) -> PyResult<Bound<'py, PyArray1<u32>>> {
    let g = graph.inner();
    let pivots = py
        .detach(|| linalg_select_maxmin_sp_pivots(&*g, num_pivots.0, seed.0, min_degree.0))
        .map_err(core_error_to_py)?;
    Ok(PyArray1::from_vec(py, pivots))
}

/// Compute Koren's degree-normalized 2D spectral initialization from `L_sym`.
#[pyfunction]
#[pyo3(
    signature = (
        graph,
        *,
        target_std = KorenSpectralConfig::default().target_std.map(StrictF64),
        tol = StrictF64(KorenSpectralConfig::default().tol),
        max_iterations = StrictUsize(KorenSpectralConfig::default().max_iters),
        seed = StrictU64(KorenSpectralConfig::default().seed),
        dtype = None,
    ),
    text_signature = "(graph, *, target_std=1.0, tol=1e-6, max_iterations=300, seed=42, dtype=None)"
)]
fn koren_spectral_init(
    py: Python<'_>,
    graph: &PyGraph,
    target_std: Option<StrictF64>,
    tol: StrictF64,
    max_iterations: StrictUsize,
    seed: StrictU64,
    dtype: Option<ScalarDtype>,
) -> PyResult<PyLayout2d> {
    let dtype = dtype.unwrap_or(ScalarDtype::F64);
    let t_std = target_std.map(|v| v.0);
    validate_koren_params(tol.0, max_iterations.0, t_std).map_err(core_error_to_py)?;
    let g = graph.inner();
    let cfg = KorenSpectralConfig::new()
        .with_dims(Some(2))
        .with_target_std(t_std)
        .with_tol(tol.0)
        .with_max_iters(max_iterations.0)
        .with_seed(seed.0);
    py.detach(|| match dtype {
        ScalarDtype::F64 => KorenSpectral::<Layout2d<f64>, _>::from_config(&*g, cfg)
            .generate()
            .map(|l| PyLayout2d::from_f64_layout(&l)),
        ScalarDtype::F32 => KorenSpectral::<Layout2d<f32>, _>::from_config(&*g, cfg)
            .generate()
            .map(|l| PyLayout2d::from_f32_layout(&l)),
    })
    .map_err(core_error_to_py)
}

type EigenpairsReturn<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    bool,
);

/// Compute the smallest `n_modes` nontrivial eigenpairs of `L_sym`.
#[pyfunction]
#[pyo3(
    signature = (
        graph,
        n_modes = StrictUsize(16),
        *,
        tol = StrictF64(LanczosEigen::default().tol),
        max_iterations = StrictUsize(LanczosEigen::default().max_iters),
        subspace_dim = LanczosEigen::default().subspace_dim.map(StrictUsize),
        seed = StrictU64(LanczosEigen::default().seed),
        laplacian_shift = StrictF64(LanczosEigen::default().laplacian_shift),
    ),
    text_signature = "(graph, n_modes=16, *, tol=1e-6, max_iterations=500, subspace_dim=None, seed=42, laplacian_shift=2.5)"
)]
#[allow(clippy::too_many_arguments)]
fn smallest_laplacian_eigenpairs<'py>(
    py: Python<'py>,
    graph: &PyGraph,
    n_modes: StrictUsize,
    tol: StrictF64,
    max_iterations: StrictUsize,
    subspace_dim: Option<StrictUsize>,
    seed: StrictU64,
    laplacian_shift: StrictF64,
) -> PyResult<EigenpairsReturn<'py>> {
    let cfg = LanczosEigen::default()
        .with_tol(tol.0)
        .with_max_iters(max_iterations.0)
        .with_subspace_dim(subspace_dim.map(|v| v.0))
        .with_seed(seed.0)
        .with_laplacian_shift(laplacian_shift.0);
    cfg.validate().map_err(core_error_to_py)?;
    let g = graph.inner();
    let res = py
        .detach(|| linalg_smallest_eigenpairs_with_config(&*g, n_modes.0, &cfg))
        .map_err(core_error_to_py)?;
    let vectors_arr = Array2::from_shape_vec((res.num_nodes, res.num_modes), res.vectors)
        .map_err(|e| dimension_mismatch_err(e.to_string()))?;
    Ok((
        PyArray1::from_vec(py, res.lambdas),
        PyArray2::from_owned_array(py, vectors_arr),
        PyArray1::from_vec(py, res.inv_sqrt_deg),
        res.used_dense_fallback,
    ))
}

/// Compute a ``dims``-dimensional ``LayoutNd`` via zero-guarded Resistance-Distance MDS (``RdMds``, Onoue, 2026).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(
    signature = (graph, dims = StrictUsize(2), *, eig_eps = StrictF64(1e-10), tol = StrictF64(1e-6), max_iterations = StrictUsize(1000), seed = StrictU64(42), degree_normalize = true, dtype = None),
    text_signature = "(graph, dims=2, *, eig_eps=1e-10, tol=1e-6, max_iterations=1000, seed=42, degree_normalize=True, dtype=None)"
)]
fn rd_mds(
    py: Python<'_>,
    graph: &PyGraph,
    dims: StrictUsize,
    eig_eps: StrictF64,
    tol: StrictF64,
    max_iterations: StrictUsize,
    seed: StrictU64,
    degree_normalize: bool,
    dtype: Option<ScalarDtype>,
) -> PyResult<PyLayoutNd> {
    let dtype = dtype.unwrap_or(ScalarDtype::F64);
    if dims.0 == 0 {
        return Err(invalid_input_err("dims must be >= 1"));
    }
    let g = graph.inner();
    let cfg = RdMdsConfig::new()
        .with_dims(Some(dims.0))
        .with_eig_eps(eig_eps.0)
        .with_tol(tol.0)
        .with_max_iters(max_iterations.0)
        .with_seed(seed.0)
        .with_degree_normalize(degree_normalize);
    py.detach(|| match dtype {
        ScalarDtype::F64 => RdMds::<LayoutNd<f64>, _>::from_config(&*g, cfg)
            .generate()
            .map(PyLayoutNd::from_f64_nd),
        ScalarDtype::F32 => RdMds::<LayoutNd<f32>, _>::from_config(&*g, cfg)
            .generate()
            .map(PyLayoutNd::from_f32_nd),
    })
    .map_err(core_error_to_py)
}

/// Sanitize non-finite entries, center, and normalize a `Layout2d` in place to `target_std`.
#[pyfunction]
#[pyo3(
    signature = (layout, *, target_std = StrictF64(1.0), seed = StrictU64(42)),
    text_signature = "(layout, *, target_std=1.0, seed=42)"
)]
fn normalize_layout_2d(
    py: Python<'_>,
    layout: &Bound<'_, PyLayout2d>,
    target_std: StrictF64,
    seed: StrictU64,
) -> PyResult<()> {
    let t_std = target_std.0;
    let seed_val = seed.0;
    let mut borrowed = layout.try_borrow_mut()?;
    match borrowed.inner_mut() {
        Layout2dInner::F64(buf) => {
            let mut soa = buf.to_layout2d();
            py.detach(|| linalg_normalize_layout_2d(&mut soa, t_std, seed_val))
                .map_err(core_error_to_py)?;
            buf.copy_from_layout2d(&soa).map_err(ffi_error_to_py)
        }
        Layout2dInner::F32(buf) => {
            let mut soa = buf.to_layout2d();
            py.detach(|| linalg_normalize_layout_2d(&mut soa, t_std, seed_val))
                .map_err(core_error_to_py)?;
            buf.copy_from_layout2d(&soa).map_err(ffi_error_to_py)
        }
    }
}

/// Median-center and Gaussian-calibrated radial quantile-scale a `Layout2d` in place.
#[pyfunction]
#[pyo3(
    signature = (layout, *, target_std = StrictF64(1.0), quantile = StrictF64(0.95), seed = StrictU64(42)),
    text_signature = "(layout, *, target_std=1.0, quantile=0.95, seed=42)"
)]
fn robust_normalize_layout_2d(
    py: Python<'_>,
    layout: &Bound<'_, PyLayout2d>,
    target_std: StrictF64,
    quantile: StrictF64,
    seed: StrictU64,
) -> PyResult<()> {
    let t_std = target_std.0;
    let q_val = quantile.0;
    let seed_val = seed.0;
    let mut borrowed = layout.try_borrow_mut()?;
    match borrowed.inner_mut() {
        Layout2dInner::F64(buf) => {
            let mut soa = buf.to_layout2d();
            py.detach(|| linalg_robust_normalize_layout_2d(&mut soa, t_std, q_val, seed_val))
                .map_err(core_error_to_py)?;
            buf.copy_from_layout2d(&soa).map_err(ffi_error_to_py)
        }
        Layout2dInner::F32(buf) => {
            let mut soa = buf.to_layout2d();
            py.detach(|| linalg_robust_normalize_layout_2d(&mut soa, t_std, q_val, seed_val))
                .map_err(core_error_to_py)?;
            buf.copy_from_layout2d(&soa).map_err(ffi_error_to_py)
        }
    }
}

/// Median-center and independently Gaussian-calibrated quantile-scale each axis of a `Layout2d` in place.
#[pyfunction]
#[pyo3(
    signature = (layout, *, target_std = StrictF64(1.0), quantile = StrictF64(0.95), seed = StrictU64(42)),
    text_signature = "(layout, *, target_std=1.0, quantile=0.95, seed=42)"
)]
fn per_axis_robust_normalize_layout_2d(
    py: Python<'_>,
    layout: &Bound<'_, PyLayout2d>,
    target_std: StrictF64,
    quantile: StrictF64,
    seed: StrictU64,
) -> PyResult<()> {
    let t_std = target_std.0;
    let q_val = quantile.0;
    let seed_val = seed.0;
    let mut borrowed = layout.try_borrow_mut()?;
    match borrowed.inner_mut() {
        Layout2dInner::F64(buf) => {
            let mut soa = buf.to_layout2d();
            py.detach(|| {
                linalg_per_axis_robust_normalize_layout_2d(&mut soa, t_std, q_val, seed_val)
            })
            .map_err(core_error_to_py)?;
            buf.copy_from_layout2d(&soa).map_err(ffi_error_to_py)
        }
        Layout2dInner::F32(buf) => {
            let mut soa = buf.to_layout2d();
            py.detach(|| {
                linalg_per_axis_robust_normalize_layout_2d(&mut soa, t_std, q_val, seed_val)
            })
            .map_err(core_error_to_py)?;
            buf.copy_from_layout2d(&soa).map_err(ffi_error_to_py)
        }
    }
}

type ResistanceEmbeddingPy<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>);
type DiffusionEmbeddingPy<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>);

/// Apply an explicit `LayoutNormalization` policy to a `Layout2d` in place.
#[pyfunction]
#[pyo3(
    signature = (layout, normalization, *, seed = StrictU64(42)),
    text_signature = "(layout, normalization, *, seed=42)"
)]
fn normalize_layout_2d_with_policy(
    py: Python<'_>,
    layout: &Bound<'_, PyLayout2d>,
    normalization: &PyLayoutNormalization,
    seed: StrictU64,
) -> PyResult<()> {
    let policy = normalization.inner.clone();
    let seed_val = seed.0;
    let mut borrowed = layout.try_borrow_mut()?;
    match borrowed.inner_mut() {
        Layout2dInner::F64(buf) => {
            let mut soa = buf.to_layout2d();
            py.detach(|| policy.apply_to(&mut soa, seed_val))
                .map_err(core_error_to_py)?;
            buf.copy_from_layout2d(&soa).map_err(ffi_error_to_py)
        }
        Layout2dInner::F32(buf) => {
            let mut soa = buf.to_layout2d();
            py.detach(|| policy.apply_to(&mut soa, seed_val))
                .map_err(core_error_to_py)?;
            buf.copy_from_layout2d(&soa).map_err(ffi_error_to_py)
        }
    }
}

/// Reweight graph edges by hub-penalizing endpoint degrees `w * (deg(u) * deg(v))^exponent`.
#[pyfunction]
#[pyo3(
    signature = (graph, *, exponent = StrictF64(0.5)),
    text_signature = "(graph, *, exponent=0.5)"
)]
fn reweight_edges_degree_penalty(
    py: Python<'_>,
    graph: &PyGraph,
    exponent: StrictF64,
) -> PyResult<PyGraph> {
    let g = graph.inner();
    let reweighted = py
        .detach(|| linalg_reweight_edges_degree_penalty(&*g, exponent.0))
        .map_err(core_error_to_py)?;
    Ok(PyGraph::from_graph(reweighted))
}

/// Pure application-side helper computing heat-diffusion time `t = -ln(p) / lambda_k`.
#[pyfunction]
#[pyo3(signature = (p, lambda_k), text_signature = "(p, lambda_k)")]
fn estimate_diffusion_time(p: StrictF64, lambda_k: StrictF64) -> PyResult<f64> {
    nb_estimate_diffusion_time(p.0, lambda_k.0).map_err(core_error_to_py)
}

/// Compute an Onoue (2026) effective-resistance spectral embedding ``(coords, lambdas_kept)``.
#[pyfunction]
#[pyo3(
    signature = (graph, dim = StrictUsize(16), *, tol = StrictF64(1e-4), max_iterations = StrictUsize(300), seed = StrictU64(42), eig_eps = StrictF64(1e-10)),
    text_signature = "(graph, dim=16, *, tol=1e-4, max_iterations=300, seed=42, eig_eps=1e-10)"
)]
fn compute_resistance_embedding<'py>(
    py: Python<'py>,
    graph: &PyGraph,
    dim: StrictUsize,
    tol: StrictF64,
    max_iterations: StrictUsize,
    seed: StrictU64,
    eig_eps: StrictF64,
) -> PyResult<ResistanceEmbeddingPy<'py>> {
    let g = graph.inner();
    let n = g.num_nodes();
    let (coords, lambdas) = py
        .detach(|| {
            nb_compute_resistance_embedding(&*g, dim.0, tol.0, max_iterations.0, seed.0, eig_eps.0)
        })
        .map_err(core_error_to_py)?;
    let k = lambdas.len();
    let arr = Array2::from_shape_vec((n, k), coords)
        .map_err(|e| dimension_mismatch_err(e.to_string()))?;
    Ok((
        PyArray2::from_owned_array(py, arr),
        PyArray1::from_vec(py, lambdas),
    ))
}

/// Compute heat-diffusion spectral embedding `(coords, lambdas)` using explicit diffusion time `t >= 0`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(
    signature = (graph, dim = StrictUsize(16), *, t = StrictF64(1.0), tol = StrictF64(1e-4), max_iterations = StrictUsize(300), seed = StrictU64(42)),
    text_signature = "(graph, dim=16, *, t=1.0, tol=1e-4, max_iterations=300, seed=42)"
)]
fn compute_diffusion_embedding<'py>(
    py: Python<'py>,
    graph: &PyGraph,
    dim: StrictUsize,
    t: StrictF64,
    tol: StrictF64,
    max_iterations: StrictUsize,
    seed: StrictU64,
) -> PyResult<DiffusionEmbeddingPy<'py>> {
    let g = graph.inner();
    let n = g.num_nodes();
    let (coords, lambdas) = py
        .detach(|| nb_compute_diffusion_embedding(&*g, dim.0, t.0, tol.0, max_iterations.0, seed.0))
        .map_err(core_error_to_py)?;
    let k = lambdas.len();
    let arr = Array2::from_shape_vec((n, k), coords)
        .map_err(|e| dimension_mismatch_err(e.to_string()))?;
    Ok((
        PyArray2::from_owned_array(py, arr),
        PyArray1::from_vec(py, lambdas),
    ))
}

type JacobiEigenPy<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>);

/// Compute all eigenpairs `(eigenvalues, eigenvectors)` of a symmetric `(N, N)` matrix
/// via cyclic Jacobi rotations in `f64`, sorted in ascending eigenvalue order.
#[pyfunction]
#[pyo3(
    signature = (matrix, *, max_sweeps = StrictUsize(120), tol = StrictF64(1e-12)),
    text_signature = "(matrix, *, max_sweeps=120, tol=1e-12)"
)]
fn symmetric_eigen_jacobi<'py>(
    py: Python<'py>,
    matrix: &Bound<'_, PyAny>,
    max_sweeps: StrictUsize,
    tol: StrictF64,
) -> PyResult<JacobiEigenPy<'py>> {
    let (flat, nrows, ncols) = extract_f64_2d(matrix, "matrix")?;
    if nrows != ncols {
        return Err(dimension_mismatch_err(format!(
            "matrix must be a square (N, N) matrix, got ({nrows}, {ncols})"
        )));
    }
    let (lambdas, vectors) = py
        .detach(|| linalg_symmetric_eigen_jacobi(&flat, nrows, max_sweeps.0, tol.0))
        .map_err(core_error_to_py)?;
    let vectors_arr = Array2::from_shape_vec((nrows, nrows), vectors)
        .map_err(|e| dimension_mismatch_err(e.to_string()))?;
    Ok((
        PyArray1::from_vec(py, lambdas),
        PyArray2::from_owned_array(py, vectors_arr),
    ))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(select_maxmin_sp_pivots, m)?)?;
    m.add_function(wrap_pyfunction!(koren_spectral_init, m)?)?;
    m.add_function(wrap_pyfunction!(rd_mds, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_layout_2d, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_layout_2d_with_policy, m)?)?;
    m.add_function(wrap_pyfunction!(robust_normalize_layout_2d, m)?)?;
    m.add_function(wrap_pyfunction!(per_axis_robust_normalize_layout_2d, m)?)?;
    m.add_function(wrap_pyfunction!(reweight_edges_degree_penalty, m)?)?;
    m.add_function(wrap_pyfunction!(smallest_laplacian_eigenpairs, m)?)?;
    m.add_function(wrap_pyfunction!(symmetric_eigen_jacobi, m)?)?;
    m.add_function(wrap_pyfunction!(compute_resistance_embedding, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_diffusion_time, m)?)?;
    m.add_function(wrap_pyfunction!(compute_diffusion_embedding, m)?)?;
    Ok(())
}
