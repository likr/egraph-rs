//! Explicit FFT grid and kernel softening policy classes for `egraph._core`.

use egraph::spatial::{IbFftGridPolicy, KernelCompensationPolicy, KernelSofteningPolicy};
use pyo3::prelude::*;

use crate::errors::core_error_to_py;
use crate::ffi_convert::{StrictF64, StrictUsize};

/// Explicit interior grid resolution policy for interpolation-based FFT repulsion.
#[pyclass(
    name = "IbFftGridPolicy",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyIbFftGridPolicy {
    pub(crate) inner: IbFftGridPolicy,
}

#[pymethods]
impl PyIbFftGridPolicy {
    /// Fixed interior grid dimensions `(nx, ny)`.
    #[staticmethod]
    #[pyo3(signature = (nx, ny), text_signature = "(nx, ny)")]
    fn fixed(nx: StrictUsize, ny: StrictUsize) -> Self {
        Self {
            inner: IbFftGridPolicy::Fixed { nx: nx.0, ny: ny.0 },
        }
    }

    /// Span-scaled grid resolution bounded within `[min_grid_dim, max_grid_dim]`.
    #[staticmethod]
    #[pyo3(
        signature = (intervals = StrictUsize(25), min_grid_dim = StrictUsize(64), max_grid_dim = StrictUsize(512)),
        text_signature = "(intervals=25, min_grid_dim=64, max_grid_dim=512)"
    )]
    fn span_scaled(
        intervals: StrictUsize,
        min_grid_dim: StrictUsize,
        max_grid_dim: StrictUsize,
    ) -> Self {
        Self {
            inner: IbFftGridPolicy::SpanScaled {
                intervals: intervals.0,
                min_grid_dim: min_grid_dim.0,
                max_grid_dim: max_grid_dim.0,
            },
        }
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            IbFftGridPolicy::Fixed { .. } => "fixed",
            IbFftGridPolicy::SpanScaled { .. } => "span_scaled",
            _ => "unknown",
        }
    }

    #[getter]
    fn nx(&self) -> Option<usize> {
        match self.inner {
            IbFftGridPolicy::Fixed { nx, .. } => Some(nx),
            _ => None,
        }
    }

    #[getter]
    fn ny(&self) -> Option<usize> {
        match self.inner {
            IbFftGridPolicy::Fixed { ny, .. } => Some(ny),
            _ => None,
        }
    }

    #[getter]
    fn intervals(&self) -> Option<usize> {
        match self.inner {
            IbFftGridPolicy::SpanScaled { intervals, .. } => Some(intervals),
            _ => None,
        }
    }

    #[getter]
    fn min_grid_dim(&self) -> Option<usize> {
        match self.inner {
            IbFftGridPolicy::SpanScaled { min_grid_dim, .. } => Some(min_grid_dim),
            _ => None,
        }
    }

    #[getter]
    fn max_grid_dim(&self) -> Option<usize> {
        match self.inner {
            IbFftGridPolicy::SpanScaled { max_grid_dim, .. } => Some(max_grid_dim),
            _ => None,
        }
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        match self.inner {
            IbFftGridPolicy::Fixed { nx, ny } => format!("IbFftGridPolicy.fixed({nx}, {ny})"),
            IbFftGridPolicy::SpanScaled {
                intervals,
                min_grid_dim,
                max_grid_dim,
            } => format!(
                "IbFftGridPolicy.span_scaled(intervals={intervals}, min_grid_dim={min_grid_dim}, max_grid_dim={max_grid_dim})"
            ),
            _ => "IbFftGridPolicy(<unknown>)".to_owned(),
        }
    }
}

/// Explicit kernel softening policy for interpolation-based FFT repulsion.
#[pyclass(
    name = "KernelSofteningPolicy",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Debug, Clone, PartialEq)]
pub struct PyKernelSofteningPolicy {
    pub(crate) inner: KernelSofteningPolicy,
}

#[pymethods]
impl PyKernelSofteningPolicy {
    /// Fixed squared softening constant `softening_sq >= 0.0`.
    #[staticmethod]
    #[pyo3(signature = (softening_sq = StrictF64(0.0)), text_signature = "(softening_sq=0.0)")]
    fn fixed(softening_sq: StrictF64) -> Self {
        Self {
            inner: KernelSofteningPolicy::Fixed(softening_sq.0),
        }
    }

    /// Explicit opt-in grid-spacing softening `s = scale * max(h_max - 1.0, 0.0)`.
    #[staticmethod]
    #[pyo3(signature = (scale = StrictF64(0.5)), text_signature = "(scale=0.5)")]
    fn grid_spacing_floor(scale: StrictF64) -> Self {
        Self {
            inner: KernelSofteningPolicy::GridSpacingFloor { scale: scale.0 },
        }
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            KernelSofteningPolicy::Fixed(_) => "fixed",
            KernelSofteningPolicy::GridSpacingFloor { .. } => "grid_spacing_floor",
            _ => "unknown",
        }
    }

    #[getter]
    fn softening_sq(&self) -> Option<f64> {
        match self.inner {
            KernelSofteningPolicy::Fixed(v) => Some(v),
            _ => None,
        }
    }

    #[getter]
    fn scale(&self) -> Option<f64> {
        match self.inner {
            KernelSofteningPolicy::GridSpacingFloor { scale } => Some(scale),
            _ => None,
        }
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        match self.inner {
            KernelSofteningPolicy::Fixed(v) => format!("KernelSofteningPolicy.fixed({v})"),
            KernelSofteningPolicy::GridSpacingFloor { scale } => {
                format!("KernelSofteningPolicy.grid_spacing_floor({scale})")
            }
            _ => "KernelSofteningPolicy(<unknown>)".to_owned(),
        }
    }
}

/// Explicit bilinear influence-function compensation policy for FFT KL repulsion.
#[pyclass(
    name = "KernelCompensationPolicy",
    module = "egraph._core",
    frozen,
    from_py_object
)]
#[derive(Debug, Clone, PartialEq)]
pub struct PyKernelCompensationPolicy {
    pub(crate) inner: KernelCompensationPolicy,
}

#[pymethods]
impl PyKernelCompensationPolicy {
    /// Raw grid-sampled kernel values (`KernelCompensationPolicy::None`).
    #[staticmethod]
    #[pyo3(text_signature = "()")]
    fn none() -> Self {
        Self {
            inner: KernelCompensationPolicy::None,
        }
    }

    /// Analytical curvature compensation with `scale` in `(0.0, 1.0]`.
    #[staticmethod]
    #[pyo3(signature = (scale = StrictF64(1.0)), text_signature = "(scale=1.0)")]
    fn curvature_compensated(scale: StrictF64) -> PyResult<Self> {
        let inner = KernelCompensationPolicy::CurvatureCompensated { scale: scale.0 };
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    /// Separable Hockney-Eastwood frequency multiplier with `blend` in `[0.0, 1.0]`.
    #[staticmethod]
    #[pyo3(signature = (blend = StrictF64(1.0)), text_signature = "(blend=1.0)")]
    fn hockney_eastwood_separable(blend: StrictF64) -> PyResult<Self> {
        let inner = KernelCompensationPolicy::HockneyEastwoodSeparable { blend: blend.0 };
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    /// Alias-corrected 2D optimal Hockney-Eastwood non-negative compensation with `blend` in `[0.0, 1.0]`.
    #[staticmethod]
    #[pyo3(signature = (blend = StrictF64(1.0)), text_signature = "(blend=1.0)")]
    fn hockney_eastwood_optimal_nonneg(blend: StrictF64) -> PyResult<Self> {
        let inner = KernelCompensationPolicy::HockneyEastwoodOptimalNonneg { blend: blend.0 };
        inner.validate().map_err(core_error_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            KernelCompensationPolicy::None => "none",
            KernelCompensationPolicy::CurvatureCompensated { .. } => "curvature_compensated",
            KernelCompensationPolicy::HockneyEastwoodSeparable { .. } => {
                "hockney_eastwood_separable"
            }
            KernelCompensationPolicy::HockneyEastwoodOptimalNonneg { .. } => {
                "hockney_eastwood_optimal_nonneg"
            }
            _ => "unknown",
        }
    }

    #[getter]
    fn scale(&self) -> Option<f64> {
        match self.inner {
            KernelCompensationPolicy::CurvatureCompensated { scale } => Some(scale),
            _ => None,
        }
    }

    #[getter]
    fn blend(&self) -> Option<f64> {
        match self.inner {
            KernelCompensationPolicy::HockneyEastwoodSeparable { blend }
            | KernelCompensationPolicy::HockneyEastwoodOptimalNonneg { blend } => Some(blend),
            _ => None,
        }
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        match self.inner {
            KernelCompensationPolicy::None => "KernelCompensationPolicy.none()".to_owned(),
            KernelCompensationPolicy::CurvatureCompensated { scale } => {
                format!("KernelCompensationPolicy.curvature_compensated({scale})")
            }
            KernelCompensationPolicy::HockneyEastwoodSeparable { blend } => {
                format!("KernelCompensationPolicy.hockney_eastwood_separable({blend})")
            }
            KernelCompensationPolicy::HockneyEastwoodOptimalNonneg { blend } => {
                format!("KernelCompensationPolicy.hockney_eastwood_optimal_nonneg({blend})")
            }
            _ => "KernelCompensationPolicy(<unknown>)".to_owned(),
        }
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyIbFftGridPolicy>()?;
    m.add_class::<PyKernelSofteningPolicy>()?;
    m.add_class::<PyKernelCompensationPolicy>()?;
    Ok(())
}
