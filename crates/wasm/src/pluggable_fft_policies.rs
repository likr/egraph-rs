//! Pluggable FFT grid, softening, and kernel-compensation policy classes for WebAssembly bindings.

use egraph::spatial::{IbFftGridPolicy, KernelCompensationPolicy, KernelSofteningPolicy};
use wasm_bindgen::prelude::*;

use crate::js_convert::{core_err_to_js, invalid_input_err};
use crate::js_options::{opt_f64_prop, opt_usize_prop};
use crate::pluggable_policies::get_kind_str;

/// Pluggable FFT grid sizing policy for IB-FFT / FIt-FFT backends.
#[wasm_bindgen(js_name = IbFftGridPolicy)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JsIbFftGridPolicy {
    pub(crate) inner: IbFftGridPolicy,
}

#[wasm_bindgen(js_class = IbFftGridPolicy)]
impl JsIbFftGridPolicy {
    pub fn fixed(nx: usize, ny: usize) -> JsIbFftGridPolicy {
        Self {
            inner: IbFftGridPolicy::Fixed { nx, ny },
        }
    }

    #[wasm_bindgen(js_name = spanScaled)]
    pub fn span_scaled(
        intervals: Option<usize>,
        min_grid_dim: Option<usize>,
        max_grid_dim: Option<usize>,
    ) -> JsIbFftGridPolicy {
        Self {
            inner: IbFftGridPolicy::SpanScaled {
                intervals: intervals.unwrap_or(25),
                min_grid_dim: min_grid_dim.unwrap_or(64),
                max_grid_dim: max_grid_dim.unwrap_or(512),
            },
        }
    }

    #[wasm_bindgen(getter)]
    pub fn kind(&self) -> String {
        match self.inner {
            IbFftGridPolicy::Fixed { .. } => "fixed",
            IbFftGridPolicy::SpanScaled { .. } => "spanScaled",
            _ => "unknown",
        }
        .to_owned()
    }
}

pub(crate) fn parse_ibfft_grid_policy(val: &JsValue) -> Result<IbFftGridPolicy, JsValue> {
    let kind = get_kind_str(val, "gridPolicy")?;
    let policy = match kind.as_str() {
        "fixed" => IbFftGridPolicy::Fixed {
            nx: opt_usize_prop(val, "nx", 64)?,
            ny: opt_usize_prop(val, "ny", 64)?,
        },
        "spanScaled" => IbFftGridPolicy::SpanScaled {
            intervals: opt_usize_prop(val, "intervals", 25)?,
            min_grid_dim: opt_usize_prop(val, "minGridDim", 64)?,
            max_grid_dim: opt_usize_prop(val, "maxGridDim", 512)?,
        },
        other => {
            return Err(invalid_input_err(format!(
                "unknown gridPolicy.kind '{other}'; expected 'fixed' or 'spanScaled'"
            )));
        }
    };
    Ok(policy)
}

/// Pluggable near-field softening policy for IB-FFT / FIt-FFT backends.
#[wasm_bindgen(js_name = KernelSofteningPolicy)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JsKernelSofteningPolicy {
    pub(crate) inner: KernelSofteningPolicy,
}

#[wasm_bindgen(js_class = KernelSofteningPolicy)]
impl JsKernelSofteningPolicy {
    pub fn fixed(softening_sq: Option<f64>) -> JsKernelSofteningPolicy {
        Self {
            inner: KernelSofteningPolicy::Fixed(softening_sq.unwrap_or(0.0)),
        }
    }

    #[wasm_bindgen(js_name = gridSpacingFloor)]
    pub fn grid_spacing_floor(scale: Option<f64>) -> JsKernelSofteningPolicy {
        Self {
            inner: KernelSofteningPolicy::GridSpacingFloor {
                scale: scale.unwrap_or(0.5),
            },
        }
    }

    #[wasm_bindgen(getter)]
    pub fn kind(&self) -> String {
        match self.inner {
            KernelSofteningPolicy::Fixed(_) => "fixed",
            KernelSofteningPolicy::GridSpacingFloor { .. } => "gridSpacingFloor",
            _ => "unknown",
        }
        .to_owned()
    }
}

pub(crate) fn parse_kernel_softening_policy(
    val: &JsValue,
) -> Result<KernelSofteningPolicy, JsValue> {
    let kind = get_kind_str(val, "softeningPolicy")?;
    let policy = match kind.as_str() {
        "fixed" => KernelSofteningPolicy::Fixed(opt_f64_prop(val, "softeningSq", 0.0)?),
        "gridSpacingFloor" => KernelSofteningPolicy::GridSpacingFloor {
            scale: opt_f64_prop(val, "scale", 0.5)?,
        },
        other => {
            return Err(invalid_input_err(format!(
                "unknown softeningPolicy.kind '{other}'; expected 'fixed' or 'gridSpacingFloor'"
            )));
        }
    };
    Ok(policy)
}

/// Pluggable bilinear influence-function compensation policy for FFT KL repulsion.
#[wasm_bindgen(js_name = KernelCompensationPolicy)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JsKernelCompensationPolicy {
    pub(crate) inner: KernelCompensationPolicy,
}

#[wasm_bindgen(js_class = KernelCompensationPolicy)]
impl JsKernelCompensationPolicy {
    pub fn none() -> Self {
        Self {
            inner: KernelCompensationPolicy::None,
        }
    }

    #[wasm_bindgen(js_name = curvatureCompensated)]
    pub fn curvature_compensated(
        scale: Option<f64>,
    ) -> Result<JsKernelCompensationPolicy, JsValue> {
        let inner = KernelCompensationPolicy::CurvatureCompensated {
            scale: scale.unwrap_or(1.0),
        };
        inner.validate().map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(js_name = hockneyEastwoodSeparable)]
    pub fn hockney_eastwood_separable(
        blend: Option<f64>,
    ) -> Result<JsKernelCompensationPolicy, JsValue> {
        let inner = KernelCompensationPolicy::HockneyEastwoodSeparable {
            blend: blend.unwrap_or(1.0),
        };
        inner.validate().map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(js_name = hockneyEastwoodOptimalNonneg)]
    pub fn hockney_eastwood_optimal_nonneg(
        blend: Option<f64>,
    ) -> Result<JsKernelCompensationPolicy, JsValue> {
        let inner = KernelCompensationPolicy::HockneyEastwoodOptimalNonneg {
            blend: blend.unwrap_or(1.0),
        };
        inner.validate().map_err(core_err_to_js)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn kind(&self) -> String {
        match self.inner {
            KernelCompensationPolicy::None => "none",
            KernelCompensationPolicy::CurvatureCompensated { .. } => "curvatureCompensated",
            KernelCompensationPolicy::HockneyEastwoodSeparable { .. } => "hockneyEastwoodSeparable",
            KernelCompensationPolicy::HockneyEastwoodOptimalNonneg { .. } => {
                "hockneyEastwoodOptimalNonneg"
            }
            _ => "unknown",
        }
        .to_owned()
    }

    #[wasm_bindgen(getter)]
    pub fn scale(&self) -> Option<f64> {
        match self.inner {
            KernelCompensationPolicy::CurvatureCompensated { scale } => Some(scale),
            _ => None,
        }
    }

    #[wasm_bindgen(getter)]
    pub fn blend(&self) -> Option<f64> {
        match self.inner {
            KernelCompensationPolicy::HockneyEastwoodSeparable { blend }
            | KernelCompensationPolicy::HockneyEastwoodOptimalNonneg { blend } => Some(blend),
            _ => None,
        }
    }
}

pub(crate) fn parse_kernel_compensation_policy(
    val: &JsValue,
) -> Result<KernelCompensationPolicy, JsValue> {
    let kind = get_kind_str(val, "kernelCompensation")?;
    let policy = match kind.as_str() {
        "none" => KernelCompensationPolicy::None,
        "curvatureCompensated" => KernelCompensationPolicy::CurvatureCompensated {
            scale: opt_f64_prop(val, "scale", 1.0)?,
        },
        "hockneyEastwoodSeparable" => KernelCompensationPolicy::HockneyEastwoodSeparable {
            blend: opt_f64_prop(val, "blend", 1.0)?,
        },
        "hockneyEastwoodOptimalNonneg" => KernelCompensationPolicy::HockneyEastwoodOptimalNonneg {
            blend: opt_f64_prop(val, "blend", 1.0)?,
        },
        other => {
            return Err(invalid_input_err(format!(
                "unknown kernelCompensation.kind '{other}'; expected 'none', 'curvatureCompensated', 'hockneyEastwoodSeparable', or 'hockneyEastwoodOptimalNonneg'"
            )));
        }
    };
    policy.validate().map_err(core_err_to_js)?;
    Ok(policy)
}
