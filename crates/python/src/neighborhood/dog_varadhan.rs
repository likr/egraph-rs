//! Regularized DoG Varadhan landmark table and ALT lower-bound distance bindings.

use egraph::linalg::SpectrumEstimateConfig;
use egraph::neighborhood::{
    DogVaradhanConfig, DogVaradhanLandmarks, DogVaradhanParamEstimate, DogVaradhanStats,
    RhghLandmarkStats,
    compute_regularized_dog_varadhan_landmarks as nb_compute_regularized_dog_varadhan_landmarks,
    compute_regularized_dog_varadhan_landmarks_from_matrix as nb_compute_regularized_dog_varadhan_landmarks_from_matrix,
    estimate_dog_varadhan_params as nb_estimate_dog_varadhan_params,
    estimate_dog_varadhan_params_from_matrix as nb_estimate_dog_varadhan_params_from_matrix,
};
use numpy::ndarray::Array2;
use numpy::{PyArray1, PyArray2};
use pyo3::prelude::*;

use crate::csr_graph::PyGraph;
use crate::errors::invalid_input_err;
use crate::ffi_convert::{StrictF64, StrictU64, StrictUsize, core_error_to_py, extract_u32_1d};
use crate::linalg::PyCsrMatrix;

#[derive(Clone)]
struct DogLandmarkMeta {
    t1: f64,
    t2: f64,
    alpha: f64,
    degree: usize,
    coarse_degree: usize,
    delta_psd: f64,
    beta_recommended: f64,
    beta_eff: f64,
    used_coarse_scaffold: bool,
}

impl From<&DogVaradhanStats> for DogLandmarkMeta {
    fn from(st: &DogVaradhanStats) -> Self {
        Self {
            t1: st.t1,
            t2: st.t2,
            alpha: st.alpha,
            degree: st.degree,
            coarse_degree: st.coarse_degree,
            delta_psd: st.delta_psd,
            beta_recommended: st.beta_recommended,
            beta_eff: st.beta_eff,
            used_coarse_scaffold: st.used_coarse_scaffold,
        }
    }
}

/// Pure application-side estimate of DoG Varadhan diffusion/degree parameters.
#[pyclass(
    name = "DogVaradhanParamEstimate",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Clone)]
pub struct PyDogVaradhanParamEstimate {
    inner: DogVaradhanParamEstimate,
}

#[pymethods]
impl PyDogVaradhanParamEstimate {
    #[getter]
    fn lambda_max(&self) -> f64 {
        self.inner.lambda_max
    }
    #[getter]
    fn t1(&self) -> f64 {
        self.inner.t1
    }
    #[getter]
    fn t2(&self) -> f64 {
        self.inner.t2
    }
    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }
    #[getter]
    fn degree(&self) -> usize {
        self.inner.degree
    }
    #[getter]
    fn coarse_degree(&self) -> usize {
        self.inner.coarse_degree
    }
    #[getter]
    fn t_coarse(&self) -> f64 {
        self.inner.t_coarse
    }
    fn __repr__(&self) -> String {
        format!(
            "DogVaradhanParamEstimate(t1={:.4}, t2={:.4}, alpha={:.4}, degree={}, coarse_degree={}, t_coarse={:.2})",
            self.inner.t1,
            self.inner.t2,
            self.inner.alpha,
            self.inner.degree,
            self.inner.coarse_degree,
            self.inner.t_coarse
        )
    }
}

/// Regularized DoG Varadhan landmark distance table (plus optional coarse diffusive scaffold)
/// supporting fast ALT lower-bound distance queries.
#[pyclass(name = "DogVaradhanLandmarks", module = "egraph._core", from_py_object)]
#[derive(Clone)]
pub struct PyDogVaradhanLandmarks {
    inner: DogVaradhanLandmarks,
    stats: DogLandmarkMeta,
}

impl PyDogVaradhanLandmarks {
    pub(crate) fn inner(&self) -> &DogVaradhanLandmarks {
        &self.inner
    }

    pub(crate) fn from_rhgh_parts(inner: DogVaradhanLandmarks, rhgh: &RhghLandmarkStats) -> Self {
        let stats = DogLandmarkMeta {
            t1: rhgh.gamma,
            t2: rhgh.gamma,
            alpha: rhgh.p_exp,
            degree: 0,
            coarse_degree: 0,
            delta_psd: 0.0,
            beta_recommended: 0.0,
            beta_eff: 0.0,
            used_coarse_scaffold: false,
        };
        Self { inner, stats }
    }
}

#[pymethods]
impl PyDogVaradhanLandmarks {
    /// Number of vertices covered by the landmark table.
    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    /// Number of landmark columns in the table.
    #[getter]
    fn num_landmarks(&self) -> usize {
        self.inner.num_landmarks()
    }

    /// Return a `uint32` NumPy copy of selected landmark vertex IDs.
    fn landmarks<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_slice(py, self.inner.landmarks())
    }

    /// Return the `(num_nodes, num_landmarks)` `float64` DoG Varadhan distance table.
    fn table<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let arr = Array2::from_shape_vec(
            (self.inner.num_nodes(), self.inner.num_landmarks()),
            self.inner.d_dog().to_vec(),
        )
        .map_err(|e| invalid_input_err(e.to_string()))?;
        Ok(PyArray2::from_owned_array(py, arr))
    }

    /// Return the `(num_nodes, num_landmarks)` `float64` coarse heat scaffold table, or `None`.
    fn coarse_table<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        let Some(dc) = self.inner.d_coarse() else {
            return Ok(None);
        };
        let arr = Array2::from_shape_vec(
            (self.inner.num_nodes(), self.inner.num_landmarks()),
            dc.to_vec(),
        )
        .map_err(|e| invalid_input_err(e.to_string()))?;
        Ok(Some(PyArray2::from_owned_array(py, arr)))
    }

    /// Effective short-range DoG diffusion time `t1`.
    #[getter]
    fn t1(&self) -> f64 {
        self.stats.t1
    }

    /// Effective long-range DoG diffusion time `t2`.
    #[getter]
    fn t2(&self) -> f64 {
        self.stats.t2
    }

    /// Effective DoG attenuation parameter `alpha`.
    #[getter]
    fn alpha(&self) -> f64 {
        self.stats.alpha
    }

    /// PSD shift `delta_psd` applied during spectral projection.
    #[getter]
    fn delta_psd(&self) -> f64 {
        self.stats.delta_psd
    }

    /// Effective rank-1 positivity floor `beta_eff` actually applied.
    #[getter]
    fn beta_eff(&self) -> f64 {
        self.stats.beta_eff
    }

    /// Diagnostic rank-1 positivity floor recommendation (`beta_recommended`); never applied automatically.
    #[getter]
    fn beta_recommended(&self) -> f64 {
        self.stats.beta_recommended
    }

    /// Chebyshev polynomial degree used for the DoG filter.
    #[getter]
    fn degree(&self) -> usize {
        self.stats.degree
    }

    /// Chebyshev polynomial degree used for the coarse heat scaffold.
    #[getter]
    fn coarse_degree(&self) -> usize {
        self.stats.coarse_degree
    }

    /// Whether the coarse diffusive heat scaffold was computed and attached.
    #[getter]
    fn used_coarse_scaffold(&self) -> bool {
        self.stats.used_coarse_scaffold
    }

    /// Evaluate landmark ALT lower-bound distances for pairs `(u[i], v[i])`.
    ///
    /// Releases the Python GIL during computation.
    #[pyo3(signature = (u, v), text_signature = "($self, u, v)")]
    fn alt_distances<'py>(
        &self,
        py: Python<'py>,
        u: &Bound<'_, PyAny>,
        v: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let u_vec = extract_u32_1d(u, "u")?;
        let v_vec = extract_u32_1d(v, "v")?;
        let out = py
            .detach(|| self.inner.alt_pair_distances(&u_vec, &v_vec))
            .map_err(core_error_to_py)?;
        Ok(PyArray1::from_vec(py, out))
    }

    /// Return the number of vertices in the landmark table.
    fn __len__(&self) -> usize {
        self.inner.num_nodes()
    }

    /// Return a concise string representation of the `DogVaradhanLandmarks`.
    fn __repr__(&self) -> String {
        format!(
            "DogVaradhanLandmarks(num_nodes={}, num_landmarks={}, used_coarse_scaffold={})",
            self.inner.num_nodes(),
            self.inner.num_landmarks(),
            if self.stats.used_coarse_scaffold {
                "True"
            } else {
                "False"
            }
        )
    }
}

/// Estimate spectral-moment DoG Varadhan parameters explicitly for a `Graph`.
#[pyfunction]
#[pyo3(
    signature = (graph, *, lambda_max = StrictF64(DogVaradhanConfig::default().lambda_max), t_coarse = StrictF64(DogVaradhanConfig::default().t_coarse)),
    text_signature = "(graph, *, lambda_max=2.0, t_coarse=48.0)"
)]
fn estimate_dog_varadhan_params(
    py: Python<'_>,
    graph: &PyGraph,
    lambda_max: StrictF64,
    t_coarse: StrictF64,
) -> PyResult<PyDogVaradhanParamEstimate> {
    let g = graph.inner();
    let est = py
        .detach(|| nb_estimate_dog_varadhan_params(&*g, lambda_max.0, t_coarse.0))
        .map_err(core_error_to_py)?;
    Ok(PyDogVaradhanParamEstimate { inner: est })
}

/// Estimate spectral-moment DoG Varadhan parameters explicitly for a symmetric PSD `CsrMatrix`.
#[pyfunction]
#[pyo3(
    signature = (
        graph,
        matrix,
        *,
        t_coarse = StrictF64(DogVaradhanConfig::default().t_coarse),
        lanczos_steps = StrictUsize(SpectrumEstimateConfig::default().lanczos_steps),
        safety_factor = StrictF64(SpectrumEstimateConfig::default().lanczos_safety_factor),
        seed = StrictU64(DogVaradhanConfig::default().seed),
    ),
    text_signature = "(graph, matrix, *, t_coarse=48.0, lanczos_steps=16, safety_factor=1.05, seed=42)"
)]
fn estimate_dog_varadhan_params_from_matrix(
    py: Python<'_>,
    graph: &PyGraph,
    matrix: &PyCsrMatrix,
    t_coarse: StrictF64,
    lanczos_steps: StrictUsize,
    safety_factor: StrictF64,
    seed: StrictU64,
) -> PyResult<PyDogVaradhanParamEstimate> {
    let spec_cfg = SpectrumEstimateConfig::default()
        .with_lanczos_steps(lanczos_steps.0)
        .with_lanczos_safety_factor(safety_factor.0)
        .with_seed(seed.0);
    let g = graph.inner();
    let mat = matrix.inner();
    let est = py
        .detach(|| nb_estimate_dog_varadhan_params_from_matrix(&*g, mat, &spec_cfg, t_coarse.0))
        .map_err(core_error_to_py)?;
    Ok(PyDogVaradhanParamEstimate { inner: est })
}

/// Compute regularized DoG Varadhan landmark tables and optional coarse diffusive scaffold.
///
/// All diffusion times, polynomial degrees, and positivity floor parameters are explicit;
/// call `estimate_dog_varadhan_params` for spectral-moment parameter suggestions.
/// Releases the Python GIL during computation.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(
    signature = (
        graph,
        *,
        degree = StrictUsize(DogVaradhanConfig::default().degree),
        coarse_degree = StrictUsize(DogVaradhanConfig::default().coarse_degree),
        num_landmarks = StrictUsize(DogVaradhanConfig::default().n_landmarks),
        seed = StrictU64(DogVaradhanConfig::default().seed),
        degree_normalize = DogVaradhanConfig::default().degree_normalize,
        p_exp = StrictF64(DogVaradhanConfig::default().p_exp),
        eps_psd = StrictF64(DogVaradhanConfig::default().eps_psd),
        t_coarse = StrictF64(DogVaradhanConfig::default().t_coarse),
        t1 = StrictF64(DogVaradhanConfig::default().t1),
        t2 = StrictF64(DogVaradhanConfig::default().t2),
        alpha = StrictF64(DogVaradhanConfig::default().alpha),
        beta_floor = StrictF64(DogVaradhanConfig::default().beta_floor),
        eps_sim = StrictF64(DogVaradhanConfig::default().eps_sim),
    ),
    text_signature = "(graph, *, degree=40, coarse_degree=75, num_landmarks=64, seed=42, degree_normalize=True, p_exp=0.5, eps_psd=1e-4, t_coarse=48.0, t1=1.0, t2=4.0, alpha=0.5, beta_floor=1e-4, eps_sim=1e-12)"
)]
fn compute_regularized_dog_varadhan_landmarks(
    py: Python<'_>,
    graph: &PyGraph,
    degree: StrictUsize,
    coarse_degree: StrictUsize,
    num_landmarks: StrictUsize,
    seed: StrictU64,
    degree_normalize: bool,
    p_exp: StrictF64,
    eps_psd: StrictF64,
    t_coarse: StrictF64,
    t1: StrictF64,
    t2: StrictF64,
    alpha: StrictF64,
    beta_floor: StrictF64,
    eps_sim: StrictF64,
) -> PyResult<PyDogVaradhanLandmarks> {
    let cfg = DogVaradhanConfig::new()
        .with_t1(t1.0)
        .with_t2(t2.0)
        .with_alpha(alpha.0)
        .with_beta_floor(beta_floor.0)
        .with_degree(degree.0)
        .with_coarse_degree(coarse_degree.0)
        .with_n_landmarks(num_landmarks.0)
        .with_eps_psd(eps_psd.0)
        .with_degree_normalize(degree_normalize)
        .with_p_exp(p_exp.0)
        .with_eps_sim(eps_sim.0)
        .with_t_coarse(t_coarse.0)
        .with_seed(seed.0);
    let g = graph.inner();
    let (inner, stats) = py
        .detach(|| nb_compute_regularized_dog_varadhan_landmarks(&*g, &cfg))
        .map_err(core_error_to_py)?;
    Ok(PyDogVaradhanLandmarks {
        inner,
        stats: DogLandmarkMeta::from(&stats),
    })
}

/// Compute regularized DoG Varadhan landmark tables from a custom symmetric PSD `CsrMatrix`
/// with an explicit `[0, lambda_max]` spectral upper bound.
///
/// Releases the Python GIL during computation.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(
    signature = (
        graph,
        matrix,
        lambda_max,
        *,
        degree = StrictUsize(DogVaradhanConfig::default().degree),
        coarse_degree = StrictUsize(DogVaradhanConfig::default().coarse_degree),
        num_landmarks = StrictUsize(DogVaradhanConfig::default().n_landmarks),
        min_degree = StrictUsize(DogVaradhanConfig::default().min_degree),
        jl_dim = StrictUsize(DogVaradhanConfig::default().jl_dim),
        seed = StrictU64(DogVaradhanConfig::default().seed),
        degree_normalize = DogVaradhanConfig::default().degree_normalize,
        p_exp = StrictF64(DogVaradhanConfig::default().p_exp),
        eps_psd = StrictF64(DogVaradhanConfig::default().eps_psd),
        t_coarse = StrictF64(DogVaradhanConfig::default().t_coarse),
        t1 = StrictF64(DogVaradhanConfig::default().t1),
        t2 = StrictF64(DogVaradhanConfig::default().t2),
        alpha = StrictF64(DogVaradhanConfig::default().alpha),
        beta_floor = StrictF64(DogVaradhanConfig::default().beta_floor),
        eps_sim = StrictF64(DogVaradhanConfig::default().eps_sim),
    ),
    text_signature = "(graph, matrix, lambda_max, *, degree=40, coarse_degree=75, num_landmarks=64, min_degree=2, jl_dim=64, seed=42, degree_normalize=True, p_exp=0.5, eps_psd=1e-4, t_coarse=48.0, t1=1.0, t2=4.0, alpha=0.5, beta_floor=1e-4, eps_sim=1e-12)"
)]
fn compute_regularized_dog_varadhan_landmarks_from_matrix(
    py: Python<'_>,
    graph: &PyGraph,
    matrix: &PyCsrMatrix,
    lambda_max: StrictF64,
    degree: StrictUsize,
    coarse_degree: StrictUsize,
    num_landmarks: StrictUsize,
    min_degree: StrictUsize,
    jl_dim: StrictUsize,
    seed: StrictU64,
    degree_normalize: bool,
    p_exp: StrictF64,
    eps_psd: StrictF64,
    t_coarse: StrictF64,
    t1: StrictF64,
    t2: StrictF64,
    alpha: StrictF64,
    beta_floor: StrictF64,
    eps_sim: StrictF64,
) -> PyResult<PyDogVaradhanLandmarks> {
    let cfg = DogVaradhanConfig::new()
        .with_t1(t1.0)
        .with_t2(t2.0)
        .with_alpha(alpha.0)
        .with_beta_floor(beta_floor.0)
        .with_degree(degree.0)
        .with_coarse_degree(coarse_degree.0)
        .with_n_landmarks(num_landmarks.0)
        .with_min_degree(min_degree.0)
        .with_jl_dim(jl_dim.0)
        .with_eps_psd(eps_psd.0)
        .with_degree_normalize(degree_normalize)
        .with_p_exp(p_exp.0)
        .with_eps_sim(eps_sim.0)
        .with_t_coarse(t_coarse.0)
        .with_seed(seed.0);
    let g = graph.inner();
    let mat = matrix.inner();
    let (inner, stats) = py
        .detach(|| {
            nb_compute_regularized_dog_varadhan_landmarks_from_matrix(&*g, mat, lambda_max.0, &cfg)
        })
        .map_err(core_error_to_py)?;
    Ok(PyDogVaradhanLandmarks {
        inner,
        stats: DogLandmarkMeta::from(&stats),
    })
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDogVaradhanParamEstimate>()?;
    m.add_class::<PyDogVaradhanLandmarks>()?;
    m.add_function(wrap_pyfunction!(estimate_dog_varadhan_params, m)?)?;
    m.add_function(wrap_pyfunction!(
        estimate_dog_varadhan_params_from_matrix,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        compute_regularized_dog_varadhan_landmarks,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        compute_regularized_dog_varadhan_landmarks_from_matrix,
        m
    )?)?;
    Ok(())
}
