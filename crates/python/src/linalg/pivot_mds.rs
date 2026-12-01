//! PivotMDS (`PivotMds`) and Representative MDS bindings.

use egraph::core::{Layout2d, LayoutGenerator as _, LayoutNd};
use egraph::linalg::{PivotMds, PivotMdsConfig};
use pyo3::prelude::*;

use super::mds::validate_euclidean_target_dims;
use super::pivot_mds_report::{PivotSource, PyPivotMdsReport, run_pivot_mds_with_report};
use crate::array_extract::extract_f64_2d_raw;
use crate::csr_graph::PyGraph;
use crate::enums::{PyDtype, PyTargetKind};
use crate::errors::{core_error_to_py, invalid_input_err, non_finite_value_err};
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictU64, StrictUsize, extract_u32_1d};
use crate::layout_buffers::PyLayout2d;
use crate::layout_nd::PyLayoutNd;
use crate::pivot_distance_extract::{PivotDistanceMatrix, extract_pivot_distances_2d};
use crate::solver_common::format_optional_usize;

/// Cooperative Pivot Multidimensional Scaling (`PivotMds`) layout generator.
#[pyclass(name = "PivotMds", module = "egraph._core")]
pub struct PyPivotMds {
    source: PivotSource,
    pivots: Option<Vec<u32>>,
    target: PyTargetKind,
    dtype: ScalarDtype,
    config: PivotMdsConfig,
}

#[pymethods]
impl PyPivotMds {
    /// Construct a `PivotMds` generator over `graph`.
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (graph, *, target = None, dims = None, num_pivots = StrictUsize(PivotMdsConfig::default().num_pivots), seed = StrictU64(PivotMdsConfig::default().seed), min_degree = StrictUsize(PivotMdsConfig::default().min_degree), target_std = PivotMdsConfig::default().target_std.map(StrictF64), pivots = None, dtype = None, tile_nodes = StrictUsize(PivotMdsConfig::default().tile_nodes)),
        text_signature = "(graph, *, target=None, dims=None, num_pivots=50, seed=42, min_degree=2, target_std=1.0, pivots=None, dtype=None, tile_nodes=256)"
    )]
    fn new(
        graph: &PyGraph,
        target: Option<PyTargetKind>,
        dims: Option<StrictUsize>,
        num_pivots: StrictUsize,
        seed: StrictU64,
        min_degree: StrictUsize,
        target_std: Option<StrictF64>,
        pivots: Option<&Bound<'_, PyAny>>,
        dtype: Option<ScalarDtype>,
        tile_nodes: StrictUsize,
    ) -> PyResult<Self> {
        let target_kind = target.unwrap_or(PyTargetKind::Layout2d);
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let resolved_dims =
            validate_euclidean_target_dims(target_kind, dims.map(|d| d.0), "PivotMds")?;
        let pivots_vec = pivots
            .filter(|p| !p.is_none())
            .map(|p| extract_u32_1d(p, "pivots"))
            .transpose()?;
        let config = PivotMdsConfig::new()
            .with_dims(resolved_dims)
            .with_num_pivots(num_pivots.0)
            .with_min_degree(min_degree.0)
            .with_seed(seed.0)
            .with_target_std(target_std.map(|v| v.0))
            .with_tile_nodes(tile_nodes.0);
        config.validate().map_err(core_error_to_py)?;
        Ok(Self {
            source: PivotSource::Graph(graph.inner().into_owned()),
            pivots: pivots_vec,
            target: target_kind,
            dtype,
            config,
        })
    }

    /// Construct a `PivotMds` generator from an `(N, K)` distance matrix.
    #[staticmethod]
    #[pyo3(
        signature = (distances_nk, *, target = None, dims = None, target_std = PivotMdsConfig::default().target_std.map(StrictF64), seed = StrictU64(PivotMdsConfig::default().seed), dtype = None, tile_nodes = StrictUsize(PivotMdsConfig::default().tile_nodes)),
        text_signature = "(distances_nk, *, target=None, dims=None, target_std=1.0, seed=42, dtype=None, tile_nodes=256)"
    )]
    fn from_distances(
        distances_nk: &Bound<'_, PyAny>,
        target: Option<PyTargetKind>,
        dims: Option<StrictUsize>,
        target_std: Option<StrictF64>,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
        tile_nodes: StrictUsize,
    ) -> PyResult<Self> {
        let target_kind = target.unwrap_or(PyTargetKind::Layout2d);
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let resolved_dims =
            validate_euclidean_target_dims(target_kind, dims.map(|d| d.0), "PivotMds")?;
        let (flat, n_nodes, n_pivots) = extract_f64_2d_raw(distances_nk, "distances_nk")?;
        let config = PivotMdsConfig::new()
            .with_dims(resolved_dims)
            .with_num_pivots(n_pivots)
            .with_seed(seed.0)
            .with_target_std(target_std.map(|v| v.0))
            .with_tile_nodes(tile_nodes.0);
        config.validate().map_err(core_error_to_py)?;
        Ok(Self {
            source: PivotSource::Distances {
                flat,
                num_nodes: n_nodes,
                num_cols: n_pivots,
            },
            pivots: None,
            target: target_kind,
            dtype,
            config,
        })
    }

    /// Construct a `PivotMds` generator from a pivot-major `(K, N)` distance matrix
    /// (`float64`, `uint32`, `uint16`, or `uint8`; integer `MAX` marks unreachable pairs).
    #[staticmethod]
    #[pyo3(
        signature = (pivot_distances_kn, *, target = None, dims = None, target_std = PivotMdsConfig::default().target_std.map(StrictF64), seed = StrictU64(PivotMdsConfig::default().seed), dtype = None, tile_nodes = StrictUsize(PivotMdsConfig::default().tile_nodes)),
        text_signature = "(pivot_distances_kn, *, target=None, dims=None, target_std=1.0, seed=42, dtype=None, tile_nodes=256)"
    )]
    fn from_pivot_distances(
        pivot_distances_kn: &Bound<'_, PyAny>,
        target: Option<PyTargetKind>,
        dims: Option<StrictUsize>,
        target_std: Option<StrictF64>,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
        tile_nodes: StrictUsize,
    ) -> PyResult<Self> {
        let target_kind = target.unwrap_or(PyTargetKind::Layout2d);
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let resolved_dims =
            validate_euclidean_target_dims(target_kind, dims.map(|d| d.0), "PivotMds")?;
        let (matrix, n_pivots, n_nodes) =
            extract_pivot_distances_2d(pivot_distances_kn, "pivot_distances_kn")?;
        if n_pivots == 0 {
            return Err(invalid_input_err("num_pivots must be >= 1"));
        }
        if let PivotDistanceMatrix::F64(ref vals) = matrix {
            for &d in vals {
                if d.is_nan() {
                    return Err(non_finite_value_err(
                        "non-finite floating-point value in PivotMds::from_pivot_distances::pivot_distances_kn",
                    ));
                }
                if d < 0.0 {
                    return Err(invalid_input_err(
                        "PivotMds::from_pivot_distances::pivot_distances_kn: distances must be >= 0",
                    ));
                }
            }
        }
        let config = PivotMdsConfig::new()
            .with_dims(resolved_dims)
            .with_num_pivots(n_pivots)
            .with_seed(seed.0)
            .with_target_std(target_std.map(|v| v.0))
            .with_tile_nodes(tile_nodes.0);
        config.validate().map_err(core_error_to_py)?;
        Ok(Self {
            source: PivotSource::PivotDistances {
                matrix,
                num_nodes: n_nodes,
                num_pivots: n_pivots,
            },
            pivots: None,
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
        let (layout, _) = self.generate_with_report(py)?;
        Ok(layout)
    }

    /// Generate the target layout alongside its spectral `PivotMdsReport` (eigenvalues and `embeddability_2d`).
    #[pyo3(signature = (), text_signature = "($self)")]
    fn generate_with_report<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyAny>, PyPivotMdsReport)> {
        run_pivot_mds_with_report(
            py,
            &self.source,
            self.pivots.as_deref(),
            self.target,
            self.dtype,
            self.config.clone(),
        )
    }

    fn __repr__(&self) -> String {
        let (source_kind, num_nodes) = match &self.source {
            PivotSource::Graph(g) => ("graph", g.num_nodes()),
            PivotSource::Distances { num_nodes, .. } => ("distances", *num_nodes),
            PivotSource::PivotDistances { num_nodes, .. } => ("pivot_distances", *num_nodes),
        };
        format!(
            "PivotMds(source={source_kind:?}, num_nodes={}, target={}, num_pivots={}, dims={}, dtype={})",
            num_nodes,
            self.target.repr_str(),
            self.config.num_pivots,
            format_optional_usize(self.config.dims),
            self.dtype.to_py().repr_str(),
        )
    }
}

/// Compute a 2D `Layout2d` via Core-First MaxMin PivotMDS (or explicit `pivots`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(
    signature = (graph, *, num_pivots = StrictUsize(PivotMdsConfig::default().num_pivots), seed = StrictU64(PivotMdsConfig::default().seed), min_degree = StrictUsize(PivotMdsConfig::default().min_degree), target_std = PivotMdsConfig::default().target_std.map(StrictF64), pivots = None, dtype = None, tile_nodes = StrictUsize(PivotMdsConfig::default().tile_nodes)),
    text_signature = "(graph, *, num_pivots=50, seed=42, min_degree=2, target_std=1.0, pivots=None, dtype=None, tile_nodes=256)"
)]
fn pivot_mds(
    py: Python<'_>,
    graph: &PyGraph,
    num_pivots: StrictUsize,
    seed: StrictU64,
    min_degree: StrictUsize,
    target_std: Option<StrictF64>,
    pivots: Option<&Bound<'_, PyAny>>,
    dtype: Option<ScalarDtype>,
    tile_nodes: StrictUsize,
) -> PyResult<PyLayout2d> {
    let dtype = dtype.unwrap_or(ScalarDtype::F64);
    let explicit_pivots = pivots
        .filter(|p| !p.is_none())
        .map(|p| extract_u32_1d(p, "pivots"))
        .transpose()?;
    let g = graph.inner();
    let cfg = PivotMdsConfig::new()
        .with_num_pivots(num_pivots.0)
        .with_min_degree(min_degree.0)
        .with_seed(seed.0)
        .with_target_std(target_std.map(|v| v.0))
        .with_tile_nodes(tile_nodes.0);
    cfg.validate().map_err(core_error_to_py)?;
    py.detach(|| match (dtype, explicit_pivots.as_deref()) {
        (ScalarDtype::F64, None) => PivotMds::<Layout2d<f64>, _>::from_config(&*g, cfg)
            .generate()
            .map(|l| PyLayout2d::from_f64_layout(&l)),
        (ScalarDtype::F32, None) => PivotMds::<Layout2d<f32>, _>::from_config(&*g, cfg)
            .generate()
            .map(|l| PyLayout2d::from_f32_layout(&l)),
        (ScalarDtype::F64, Some(p)) => PivotMds::<Layout2d<f64>, _>::from_config(&*g, cfg)
            .with_pivots(p)
            .generate()
            .map(|l| PyLayout2d::from_f64_layout(&l)),
        (ScalarDtype::F32, Some(p)) => PivotMds::<Layout2d<f32>, _>::from_config(&*g, cfg)
            .with_pivots(p)
            .generate()
            .map(|l| PyLayout2d::from_f32_layout(&l)),
    })
    .map_err(core_error_to_py)
}

/// Compute a 2D `Layout2d` via Core-First MaxMin PivotMDS with optional isotropic std normalization.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(
    signature = (graph, *, num_pivots = StrictUsize(PivotMdsConfig::default().num_pivots), seed = StrictU64(PivotMdsConfig::default().seed), min_degree = StrictUsize(PivotMdsConfig::default().min_degree), target_std = PivotMdsConfig::default().target_std.map(StrictF64), dtype = None, tile_nodes = StrictUsize(PivotMdsConfig::default().tile_nodes)),
    text_signature = "(graph, *, num_pivots=50, seed=42, min_degree=2, target_std=1.0, dtype=None, tile_nodes=256)"
)]
fn pivot_mds_init(
    py: Python<'_>,
    graph: &PyGraph,
    num_pivots: StrictUsize,
    seed: StrictU64,
    min_degree: StrictUsize,
    target_std: Option<StrictF64>,
    dtype: Option<ScalarDtype>,
    tile_nodes: StrictUsize,
) -> PyResult<PyLayout2d> {
    pivot_mds(
        py, graph, num_pivots, seed, min_degree, target_std, None, dtype, tile_nodes,
    )
}

/// Compute a 2D `Layout2d` via PivotMDS from a precomputed `(N, K)` distance matrix.
#[pyfunction]
#[pyo3(
    signature = (distances_nk, *, target_std = PivotMdsConfig::default().target_std.map(StrictF64), seed = StrictU64(PivotMdsConfig::default().seed), dtype = None, tile_nodes = StrictUsize(PivotMdsConfig::default().tile_nodes)),
    text_signature = "(distances_nk, *, target_std=1.0, seed=42, dtype=None, tile_nodes=256)"
)]
fn pivot_mds_from_distances(
    py: Python<'_>,
    distances_nk: &Bound<'_, PyAny>,
    target_std: Option<StrictF64>,
    seed: StrictU64,
    dtype: Option<ScalarDtype>,
    tile_nodes: StrictUsize,
) -> PyResult<PyLayout2d> {
    let dtype = dtype.unwrap_or(ScalarDtype::F64);
    let (flat, n_nodes, n_pivots) = extract_f64_2d_raw(distances_nk, "distances_nk")?;
    let cfg = PivotMdsConfig::new()
        .with_seed(seed.0)
        .with_target_std(target_std.map(|v| v.0))
        .with_tile_nodes(tile_nodes.0);
    cfg.validate().map_err(core_error_to_py)?;
    py.detach(|| match dtype {
        ScalarDtype::F64 => {
            PivotMds::<Layout2d<f64>, f64>::from_distances(&flat, n_nodes, n_pivots)
                .with_config(cfg)
                .generate()
                .map(|l| PyLayout2d::from_f64_layout(&l))
        }
        ScalarDtype::F32 => {
            PivotMds::<Layout2d<f32>, f64>::from_distances(&flat, n_nodes, n_pivots)
                .with_config(cfg)
                .generate()
                .map(|l| PyLayout2d::from_f32_layout(&l))
        }
    })
    .map_err(core_error_to_py)
}

/// Compute a `dims`-dimensional `LayoutNd` via Representative/Landmark MDS from an `(N, R)` distance matrix.
#[pyfunction]
#[pyo3(
    signature = (distances_to_reps, dims = StrictUsize(2), *, dtype = None, tile_nodes = StrictUsize(PivotMdsConfig::default().tile_nodes)),
    text_signature = "(distances_to_reps, dims=2, *, dtype=None, tile_nodes=256)"
)]
fn representative_mds(
    py: Python<'_>,
    distances_to_reps: &Bound<'_, PyAny>,
    dims: StrictUsize,
    dtype: Option<ScalarDtype>,
    tile_nodes: StrictUsize,
) -> PyResult<PyLayoutNd> {
    let dtype = dtype.unwrap_or(ScalarDtype::F64);
    if dims.0 == 0 {
        return Err(invalid_input_err("dims must be >= 1"));
    }
    let (flat, n_nodes, n_reps) = extract_f64_2d_raw(distances_to_reps, "distances_to_reps")?;
    let cfg = PivotMdsConfig::new()
        .with_dims(Some(dims.0))
        .with_target_std(None)
        .with_tile_nodes(tile_nodes.0);
    cfg.validate().map_err(core_error_to_py)?;
    py.detach(|| match dtype {
        ScalarDtype::F64 => PivotMds::<LayoutNd<f64>, f64>::from_distances(&flat, n_nodes, n_reps)
            .with_config(cfg)
            .generate()
            .map(PyLayoutNd::from_f64_nd),
        ScalarDtype::F32 => PivotMds::<LayoutNd<f32>, f64>::from_distances(&flat, n_nodes, n_reps)
            .with_config(cfg)
            .generate()
            .map(PyLayoutNd::from_f32_nd),
    })
    .map_err(core_error_to_py)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPivotMds>()?;
    m.add_class::<PyPivotMdsReport>()?;
    m.add_function(wrap_pyfunction!(pivot_mds, m)?)?;
    m.add_function(wrap_pyfunction!(pivot_mds_init, m)?)?;
    m.add_function(wrap_pyfunction!(pivot_mds_from_distances, m)?)?;
    m.add_function(wrap_pyfunction!(representative_mds, m)?)?;
    Ok(())
}
