//! Hub-damping policy wrapper (`IbUmapHubDamping`) and shared configuration builder for `IbUmapSolver`.

use egraph::layout::{
    IbFft, IbUmapBackend2d, IbUmapConfig, IbUmapHubDamping,
    neighbor::{BarnesHut as NeighborBarnesHut, Exact as NeighborExact},
};
use numpy::PyArray1;
use pyo3::prelude::*;

use crate::array_extract::extract_f64_1d;
use crate::enums::{PyFieldRepulsionBackend, PyTargetKind};
use crate::errors::{core_error_to_py, invalid_input_err, unsupported_operation_err};
use crate::ffi_convert::StrictF64;

use super::fit_field_stats::build_ibfft_config;

/// Per-vertex hub-damping policy for `IbUmapSolver`.
#[pyclass(
    name = "IbUmapHubDamping",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Debug, Clone, PartialEq)]
pub struct PyIbUmapHubDamping {
    pub(super) inner: IbUmapHubDamping,
}

#[pymethods]
impl PyIbUmapHubDamping {
    /// Disable hub damping (`eta_i = 1.0`).
    #[staticmethod]
    #[pyo3(text_signature = "()")]
    fn none() -> Self {
        Self {
            inner: IbUmapHubDamping::None,
        }
    }

    /// Classic inverse-degree hub damping (`eta_i = 1 / max(deg(i), 1)`).
    #[staticmethod]
    #[pyo3(text_signature = "()")]
    fn inverse_degree() -> Self {
        Self {
            inner: IbUmapHubDamping::InverseDegree,
        }
    }

    /// Median-row-sum hub damping preserving unit step sizes on typical vertices.
    #[staticmethod]
    #[pyo3(text_signature = "()")]
    fn median_row_sum() -> Self {
        Self {
            inner: IbUmapHubDamping::MedianRowSum,
        }
    }

    /// Generalized inverse-degree power hub damping (`eta_i = max(deg(i), 1)**(-exponent)`).
    #[staticmethod]
    #[pyo3(signature = (exponent), text_signature = "(exponent)")]
    fn inverse_degree_power(exponent: StrictF64) -> PyResult<Self> {
        let inner = IbUmapHubDamping::InverseDegreePower {
            exponent: exponent.0,
        };
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    /// Explicit caller-supplied per-vertex hub damping factors `eta_i >= 0.0`.
    #[staticmethod]
    #[pyo3(signature = (hub_eta), text_signature = "(hub_eta)")]
    fn explicit(hub_eta: &Bound<'_, PyAny>) -> PyResult<Self> {
        let values = extract_f64_1d(hub_eta, "hub_eta")?;
        let inner = IbUmapHubDamping::Explicit(values);
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match &self.inner {
            IbUmapHubDamping::None => "none",
            IbUmapHubDamping::InverseDegree => "inverse_degree",
            IbUmapHubDamping::MedianRowSum => "median_row_sum",
            IbUmapHubDamping::InverseDegreePower { .. } => "inverse_degree_power",
            IbUmapHubDamping::Explicit(_) => "explicit",
            _ => "unknown",
        }
    }

    #[getter]
    fn exponent(&self) -> Option<f64> {
        match &self.inner {
            IbUmapHubDamping::InverseDegreePower { exponent } => Some(*exponent),
            _ => None,
        }
    }

    #[getter]
    fn hub_eta<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        match &self.inner {
            IbUmapHubDamping::Explicit(values) => Some(PyArray1::from_slice(py, values)),
            _ => None,
        }
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        match &self.inner {
            IbUmapHubDamping::None => "IbUmapHubDamping.none()".to_owned(),
            IbUmapHubDamping::InverseDegree => "IbUmapHubDamping.inverse_degree()".to_owned(),
            IbUmapHubDamping::MedianRowSum => "IbUmapHubDamping.median_row_sum()".to_owned(),
            IbUmapHubDamping::InverseDegreePower { exponent } => {
                format!("IbUmapHubDamping.inverse_degree_power({exponent})")
            }
            IbUmapHubDamping::Explicit(v) => {
                format!("IbUmapHubDamping.explicit(<{} values>)", v.len())
            }
            _ => "IbUmapHubDamping(<unknown>)".to_owned(),
        }
    }
}

pub(super) struct IbUmapCommonOpts<'a, 'py> {
    pub(super) target: PyTargetKind,
    pub(super) backend: PyFieldRepulsionBackend,
    pub(super) iterations: usize,
    pub(super) learning_rate: f64,
    pub(super) min_dist: f64,
    pub(super) spread: f64,
    pub(super) a: Option<f64>,
    pub(super) b: Option<f64>,
    pub(super) c_k: f64,
    pub(super) repulsive_eps: f64,
    pub(super) tau_scale: f64,
    pub(super) sigma_iters: usize,
    pub(super) sigma_tolerance: f64,
    pub(super) tier2_margin: f64,
    pub(super) min_dist_sq_clamp: f64,
    pub(super) eps_dist: f64,
    pub(super) hub_damping: bool,
    pub(super) hub_damping_mode: Option<&'a PyIbUmapHubDamping>,
    pub(super) hub_eta: Option<&'a Bound<'py, PyAny>>,
    pub(super) normalize_attraction_by_median_row_sum: bool,
    pub(super) theta: f64,
    pub(super) quadtree_max_depth: usize,
    pub(super) coincident_dist_sq: f64,
    pub(super) interpolation_order: usize,
    pub(super) intervals: usize,
    pub(super) min_grid_dim: usize,
    pub(super) max_grid_dim: usize,
    pub(super) seed: u64,
}

macro_rules! ib_umap_common_opts {
    (
        $target:expr, $backend:expr, $iterations:expr, $learning_rate:expr,
        $min_dist:expr, $spread:expr, $a:expr, $b:expr, $c_k:expr, $repulsive_eps:expr,
        $tau_scale:expr, $sigma_iters:expr, $sigma_tolerance:expr, $tier2_margin:expr,
        $min_dist_sq_clamp:expr, $eps_dist:expr, $hub_damping:expr, $hub_damping_mode:expr,
        $hub_eta:expr, $normalize_attraction:expr, $theta:expr, $quadtree_max_depth:expr,
        $coincident_dist_sq:expr, $interpolation_order:expr, $intervals:expr,
        $min_grid_dim:expr, $max_grid_dim:expr, $seed:expr
    ) => {
        super::ib_umap_damping::IbUmapCommonOpts {
            target: $target.unwrap_or(PyTargetKind::Layout2d),
            backend: $backend.unwrap_or(PyFieldRepulsionBackend::IbFft),
            iterations: $iterations.0,
            learning_rate: $learning_rate.0,
            min_dist: $min_dist.0,
            spread: $spread.0,
            a: $a.map(|v| v.0),
            b: $b.map(|v| v.0),
            c_k: $c_k.0,
            repulsive_eps: $repulsive_eps.0,
            tau_scale: $tau_scale.0,
            sigma_iters: $sigma_iters.0,
            sigma_tolerance: $sigma_tolerance.0,
            tier2_margin: $tier2_margin.0,
            min_dist_sq_clamp: $min_dist_sq_clamp.0,
            eps_dist: $eps_dist.0,
            hub_damping: $hub_damping,
            hub_damping_mode: $hub_damping_mode,
            hub_eta: $hub_eta,
            normalize_attraction_by_median_row_sum: $normalize_attraction,
            theta: $theta.0,
            quadtree_max_depth: $quadtree_max_depth.0,
            coincident_dist_sq: $coincident_dist_sq.0,
            interpolation_order: $interpolation_order.unwrap_or(InterpolationOrderArg(1)).0,
            intervals: $intervals.0,
            min_grid_dim: $min_grid_dim.0,
            max_grid_dim: $max_grid_dim.0,
            seed: $seed.0,
        }
    };
}

pub(super) fn build_ib_umap_config(
    opts: IbUmapCommonOpts<'_, '_>,
) -> PyResult<(IbUmapConfig, IbUmapBackend2d)> {
    if opts.target != PyTargetKind::Layout2d {
        return Err(unsupported_operation_err(format!(
            "IbUmapSolver only supports TargetKind.Layout2d, got {}",
            opts.target.repr_str()
        )));
    }
    let bh = NeighborBarnesHut::new(opts.theta)
        .with_quadtree_max_depth(opts.quadtree_max_depth)
        .with_coincident_dist_sq(opts.coincident_dist_sq);
    bh.validate().map_err(core_error_to_py)?;
    let ibfft = build_ibfft_config(
        opts.interpolation_order,
        opts.intervals,
        opts.min_grid_dim,
        opts.max_grid_dim,
    )?;
    ibfft.validate().map_err(core_error_to_py)?;
    let backend_2d = match opts.backend {
        PyFieldRepulsionBackend::Auto | PyFieldRepulsionBackend::IbFft => {
            IbUmapBackend2d::IbFft(IbFft::new().with_ibfft(ibfft))
        }
        PyFieldRepulsionBackend::BarnesHut => IbUmapBackend2d::BarnesHut(bh),
        PyFieldRepulsionBackend::Exact => IbUmapBackend2d::Exact(NeighborExact::new()),
    };
    backend_2d.validate().map_err(core_error_to_py)?;

    let explicit_eta = match opts.hub_eta {
        Some(obj) if !obj.is_none() => Some(extract_f64_1d(obj, "hub_eta")?),
        _ => None,
    };
    if opts.hub_damping_mode.is_some() && explicit_eta.is_some() {
        return Err(invalid_input_err(
            "IbUmapSolver: cannot specify both hub_damping_mode and hub_eta",
        ));
    }

    let mut cfg = IbUmapConfig::new()
        .with_iterations(opts.iterations)
        .with_learning_rate(opts.learning_rate)
        .with_min_dist(opts.min_dist)
        .with_spread(opts.spread)
        .with_a(opts.a)
        .with_b(opts.b)
        .with_c_k(opts.c_k)
        .with_repulsive_eps(opts.repulsive_eps)
        .with_tau_scale(opts.tau_scale)
        .with_normalize_attraction_by_median_row_sum(opts.normalize_attraction_by_median_row_sum)
        .with_seed(opts.seed);
    cfg.sigma_iters = opts.sigma_iters;
    cfg.sigma_tolerance = opts.sigma_tolerance;
    cfg.tier2_margin = opts.tier2_margin;
    cfg.min_dist_sq_clamp = opts.min_dist_sq_clamp;
    cfg.eps_dist = opts.eps_dist;

    if let Some(eta_vec) = explicit_eta {
        if !opts.hub_damping {
            return Err(invalid_input_err(
                "IbUmapSolver: hub_damping=False conflicts with explicit hub_eta",
            ));
        }
        cfg = cfg.with_hub_eta(eta_vec);
    } else if let Some(mode) = opts.hub_damping_mode {
        if !opts.hub_damping && !matches!(mode.inner, IbUmapHubDamping::None) {
            return Err(invalid_input_err(
                "IbUmapSolver: hub_damping=False conflicts with explicit hub_damping_mode",
            ));
        }
        cfg = cfg.with_hub_damping_mode(mode.inner.clone());
    } else {
        cfg = cfg.with_hub_damping(opts.hub_damping);
    }

    cfg.validate().map_err(core_error_to_py)?;
    cfg.effective_hub_damping_mode().map_err(core_error_to_py)?;
    Ok((cfg, backend_2d))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyIbUmapHubDamping>()?;
    Ok(())
}
