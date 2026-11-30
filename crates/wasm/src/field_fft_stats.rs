//! WebAssembly `FieldFftStats` telemetry wrapper for `TFdpSolver` and `IbUmapSolver`.

use egraph::layout::FieldFftStats;
use wasm_bindgen::prelude::*;

/// Per-step `IbFft` field telemetry counters returned by `TFdpSolver.lastFftStats()` and
/// `IbUmapSolver.lastFftStats()`.
#[wasm_bindgen(js_name = FieldFftStats)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsFieldFftStats {
    inner: FieldFftStats,
}

impl JsFieldFftStats {
    pub(crate) fn from_core(inner: &FieldFftStats) -> Self {
        Self {
            inner: inner.clone(),
        }
    }
}

#[wasm_bindgen(js_class = FieldFftStats)]
impl JsFieldFftStats {
    /// Number of forward 2D FFTs executed on particle charge grids.
    #[wasm_bindgen(getter, js_name = particleForwardFfts)]
    pub fn particle_forward_ffts(&self) -> f64 {
        self.inner.particle_forward_ffts as f64
    }

    /// Number of forward 2D FFTs executed on kernel grids.
    #[wasm_bindgen(getter, js_name = kernelForwardFfts)]
    pub fn kernel_forward_ffts(&self) -> f64 {
        self.inner.kernel_forward_ffts as f64
    }

    /// Number of inverse 2D FFTs executed.
    #[wasm_bindgen(getter, js_name = inverseFfts)]
    pub fn inverse_ffts(&self) -> f64 {
        self.inner.inverse_ffts as f64
    }

    /// Total `fft_2d` calls for this step.
    #[wasm_bindgen(getter, js_name = totalFft2dCalls)]
    pub fn total_fft_2d_calls(&self) -> f64 {
        self.inner.total_fft_2d_calls as f64
    }

    /// Active FFT grid width.
    #[wasm_bindgen(getter)]
    pub fn nx(&self) -> usize {
        self.inner.nx
    }

    /// Active FFT grid height.
    #[wasm_bindgen(getter)]
    pub fn ny(&self) -> usize {
        self.inner.ny
    }
}
