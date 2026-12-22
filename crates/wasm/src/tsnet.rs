//! Cooperative unified `TsNetSolver` (`f32`) WebAssembly bindings supporting
//! Policy 1A + Option 1 `(target, backend)` dispatch across 2D, 3D, N-D, and Manifolds.

use std::sync::Arc;

use egraph::core::{Layout2d, Layout3d, LayoutNd, ManifoldKind, ManifoldLayout2d};
use egraph::layout::{
    TsNetConfig, TsNetSolver, TsNetStage, UnifiedMetricAnchor,
    neighbor::{Exact as NeighborExact, TsNetBackend2d, TsNetBackend3d},
};
use egraph::neighborhood::TwoHopSamplingMode;
use egraph::spatial::FitFieldStats;
use wasm_bindgen::prelude::*;

use crate::csr_graph::JsGraph;
use crate::enums::{
    SolverStatus, TargetKind, TsNetBackend, TwoHopSamplingMode as JsTwoHopSamplingMode,
};
use crate::js_convert::{core_err_to_js, parse_f64_sequence};
use crate::js_options::{check_options_arg, get_prop, opt_f64_prop, opt_usize_prop};
use crate::neighborhood_types::{JsKnnGraph, JsSparseProbabilities};
use crate::tsnet_options::{
    TsNetBackendChoice, parse_tsnet_options, tsnet_resolved_backend_2d, tsnet_resolved_backend_3d,
};

#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub(crate) enum TsNetInner {
    Dim2(TsNetSolver<Layout2d<f32>, TsNetBackend2d>),
    Dim3(TsNetSolver<Layout3d<f32>, TsNetBackend3d>),
    DimN(TsNetSolver<LayoutNd<f32>, NeighborExact>),
    Manifold(TsNetSolver<ManifoldLayout2d<f32>, NeighborExact>),
}

/// FFT field telemetry counters returned by `TsNetSolver.lastFftStats()`.
#[wasm_bindgen(js_name = FitFieldStats)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsFitFieldStats {
    inner: FitFieldStats,
}

#[wasm_bindgen(js_class = FitFieldStats)]
impl JsFitFieldStats {
    #[wasm_bindgen(getter, js_name = particleForwardFfts)]
    pub fn particle_forward_ffts(&self) -> f64 {
        self.inner.particle_forward_ffts as f64
    }

    #[wasm_bindgen(getter, js_name = kernelForwardFfts)]
    pub fn kernel_forward_ffts(&self) -> f64 {
        self.inner.kernel_forward_ffts as f64
    }

    #[wasm_bindgen(getter, js_name = inverseFfts)]
    pub fn inverse_ffts(&self) -> f64 {
        self.inner.inverse_ffts as f64
    }

    #[wasm_bindgen(getter, js_name = totalFft2dCalls)]
    pub fn total_fft_2d_calls(&self) -> f64 {
        self.inner.total_fft_2d_calls as f64
    }

    #[wasm_bindgen(getter, js_name = kernelCacheHits)]
    pub fn kernel_cache_hits(&self) -> f64 {
        self.inner.kernel_cache_hits as f64
    }
}

/// Cooperative unified tsNET / BH-tsNET / FIt-tsNET / L-tsNET solver (`f32`).
#[wasm_bindgen(js_name = TsNetSolver)]
#[derive(Debug, Clone)]
pub struct JsTsNetSolver {
    inner: TsNetInner,
    sampling_mode: Option<TwoHopSamplingMode>,
    locked_manifold: Option<ManifoldKind>,
}

impl JsTsNetSolver {
    pub(crate) fn from_parts(inner: TsNetInner, sampling_mode: Option<TwoHopSamplingMode>) -> Self {
        Self {
            inner,
            sampling_mode,
            locked_manifold: None,
        }
    }

    pub(crate) fn inner(&self) -> &TsNetInner {
        &self.inner
    }

    pub(crate) fn inner_mut(&mut self) -> &mut TsNetInner {
        &mut self.inner
    }

    pub(crate) fn locked_manifold_mut(&mut self) -> &mut Option<ManifoldKind> {
        &mut self.locked_manifold
    }

    pub(crate) fn build_probabilities(
        probs: &JsSparseProbabilities,
        cfg: TsNetConfig,
        backend: TsNetBackendChoice,
    ) -> Result<TsNetInner, JsValue> {
        Self::build_probabilities_with_conformal(probs, None, None, cfg, backend)
    }

    pub(crate) fn build_probabilities_with_conformal(
        probs: &JsSparseProbabilities,
        edge_tether: Option<Vec<f32>>,
        metric_anchor: Option<Arc<UnifiedMetricAnchor>>,
        cfg: TsNetConfig,
        backend: TsNetBackendChoice,
    ) -> Result<TsNetInner, JsValue> {
        let p = probs.inner().clone();
        match backend {
            TsNetBackendChoice::Dim2(b) => TsNetSolver::<Layout2d<f32>, TsNetBackend2d>::from_probabilities_with_shared_conformal_and_backend(
                p, edge_tether, metric_anchor, cfg, b,
            )
            .map(TsNetInner::Dim2),
            TsNetBackendChoice::Dim3(b) => TsNetSolver::<Layout3d<f32>, TsNetBackend3d>::from_probabilities_with_shared_conformal_and_backend(
                p, edge_tether, metric_anchor, cfg, b,
            )
            .map(TsNetInner::Dim3),
            TsNetBackendChoice::DimN(b) => TsNetSolver::<LayoutNd<f32>, NeighborExact>::from_probabilities_with_shared_conformal_and_backend(
                p, edge_tether, metric_anchor, cfg, b,
            )
            .map(TsNetInner::DimN),
            TsNetBackendChoice::Manifold(b) => TsNetSolver::<ManifoldLayout2d<f32>, NeighborExact>::from_probabilities_with_shared_conformal_and_backend(
                p, edge_tether, metric_anchor, cfg, b,
            )
            .map(TsNetInner::Manifold),
        }
        .map_err(core_err_to_js)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_row_normalized_config(
        graph: &JsGraph,
        rn_cfg: &egraph::neighborhood::RowNormalized12HopConfig,
        cfg: TsNetConfig,
        backend: TsNetBackendChoice,
    ) -> Result<TsNetInner, JsValue> {
        let g = graph.inner();
        match backend {
            TsNetBackendChoice::Dim2(b) => TsNetSolver::<Layout2d<f32>, TsNetBackend2d>::from_graph_row_normalized_with_config_and_backend(
                g, rn_cfg, cfg, b,
            ).map(TsNetInner::Dim2),
            TsNetBackendChoice::Dim3(b) => TsNetSolver::<Layout3d<f32>, TsNetBackend3d>::from_graph_row_normalized_with_config_and_backend(
                g, rn_cfg, cfg, b,
            ).map(TsNetInner::Dim3),
            TsNetBackendChoice::DimN(b) => TsNetSolver::<LayoutNd<f32>, NeighborExact>::from_graph_row_normalized_with_config_and_backend(
                g, rn_cfg, cfg, b,
            ).map(TsNetInner::DimN),
            TsNetBackendChoice::Manifold(b) => TsNetSolver::<ManifoldLayout2d<f32>, NeighborExact>::from_graph_row_normalized_with_config_and_backend(
                g, rn_cfg, cfg, b,
            ).map(TsNetInner::Manifold),
        }
        .map_err(core_err_to_js)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_row_normalized_config_conformal(
        graph: &JsGraph,
        rn_cfg: &egraph::neighborhood::RowNormalized12HopConfig,
        metric_anchor: Arc<UnifiedMetricAnchor>,
        cfg: TsNetConfig,
        backend: TsNetBackendChoice,
    ) -> Result<TsNetInner, JsValue> {
        let g = graph.inner();
        match backend {
            TsNetBackendChoice::Dim2(b) => TsNetSolver::<Layout2d<f32>, TsNetBackend2d>::from_graph_row_normalized_with_config_shared_conformal_and_backend(
                g, rn_cfg, cfg, metric_anchor, b,
            ).map(TsNetInner::Dim2),
            TsNetBackendChoice::Dim3(b) => TsNetSolver::<Layout3d<f32>, TsNetBackend3d>::from_graph_row_normalized_with_config_shared_conformal_and_backend(
                g, rn_cfg, cfg, metric_anchor, b,
            ).map(TsNetInner::Dim3),
            TsNetBackendChoice::DimN(b) => TsNetSolver::<LayoutNd<f32>, NeighborExact>::from_graph_row_normalized_with_config_shared_conformal_and_backend(
                g, rn_cfg, cfg, metric_anchor, b,
            ).map(TsNetInner::DimN),
            TsNetBackendChoice::Manifold(b) => TsNetSolver::<ManifoldLayout2d<f32>, NeighborExact>::from_graph_row_normalized_with_config_shared_conformal_and_backend(
                g, rn_cfg, cfg, metric_anchor, b,
            ).map(TsNetInner::Manifold),
        }
        .map_err(core_err_to_js)
    }
}

#[wasm_bindgen(js_class = TsNetSolver)]
impl JsTsNetSolver {
    #[wasm_bindgen(constructor)]
    pub fn new(graph: &JsGraph, options: &JsValue) -> Result<JsTsNetSolver, JsValue> {
        Self::pure_2hop(graph, options)
    }

    #[wasm_bindgen(js_name = pure2Hop)]
    pub fn pure_2hop(graph: &JsGraph, options: &JsValue) -> Result<JsTsNetSolver, JsValue> {
        let (cfg, _, backend) = parse_tsnet_options(options, "TsNetSolver.pure2Hop")?;
        let g = graph.inner();
        let inner =
            match backend {
                TsNetBackendChoice::Dim2(b) => {
                    TsNetSolver::<Layout2d<f32>, TsNetBackend2d>::from_graph_pure_2hop_with_backend(
                        g, cfg, b,
                    )
                    .map(TsNetInner::Dim2)
                }
                TsNetBackendChoice::Dim3(b) => {
                    TsNetSolver::<Layout3d<f32>, TsNetBackend3d>::from_graph_pure_2hop_with_backend(
                        g, cfg, b,
                    )
                    .map(TsNetInner::Dim3)
                }
                TsNetBackendChoice::DimN(b) => {
                    TsNetSolver::<LayoutNd<f32>, NeighborExact>::from_graph_pure_2hop_with_backend(
                        g, cfg, b,
                    )
                    .map(TsNetInner::DimN)
                }
                TsNetBackendChoice::Manifold(b) => TsNetSolver::<
                    ManifoldLayout2d<f32>,
                    NeighborExact,
                >::from_graph_pure_2hop_with_backend(
                    g, cfg, b
                )
                .map(TsNetInner::Manifold),
            }
            .map_err(core_err_to_js)?;
        Ok(Self::from_parts(inner, None))
    }

    #[wasm_bindgen(js_name = fromKnn)]
    pub fn from_knn(knn: &JsKnnGraph, options: &JsValue) -> Result<JsTsNetSolver, JsValue> {
        let (cfg, _, backend) = parse_tsnet_options(options, "TsNetSolver.fromKnn")?;
        let has_opts = check_options_arg(options, "TsNetSolver.fromKnn")?;
        let uni = if has_opts {
            opt_f64_prop(options, "uniformPerplexity", 15.0)?
        } else {
            15.0
        };
        let perplexities: Option<Vec<f64>> = if has_opts {
            let p_val = get_prop(options, "perplexities")?;
            if p_val.is_undefined() || p_val.is_null() {
                None
            } else {
                Some(parse_f64_sequence(&p_val, "perplexities")?)
            }
        } else {
            None
        };
        let p_ref = perplexities.as_deref();
        let k = knn.inner();
        let inner = match backend {
            TsNetBackendChoice::Dim2(b) => {
                TsNetSolver::<Layout2d<f32>, TsNetBackend2d>::from_knn_with_backend(
                    k, p_ref, uni, cfg, b,
                )
                .map(TsNetInner::Dim2)
            }
            TsNetBackendChoice::Dim3(b) => {
                TsNetSolver::<Layout3d<f32>, TsNetBackend3d>::from_knn_with_backend(
                    k, p_ref, uni, cfg, b,
                )
                .map(TsNetInner::Dim3)
            }
            TsNetBackendChoice::DimN(b) => {
                TsNetSolver::<LayoutNd<f32>, NeighborExact>::from_knn_with_backend(
                    k, p_ref, uni, cfg, b,
                )
                .map(TsNetInner::DimN)
            }
            TsNetBackendChoice::Manifold(b) => {
                TsNetSolver::<ManifoldLayout2d<f32>, NeighborExact>::from_knn_with_backend(
                    k, p_ref, uni, cfg, b,
                )
                .map(TsNetInner::Manifold)
            }
        }
        .map_err(core_err_to_js)?;
        Ok(Self::from_parts(inner, None))
    }

    #[wasm_bindgen(js_name = fromProbabilities)]
    pub fn from_probabilities(
        probs: &JsSparseProbabilities,
        options: &JsValue,
    ) -> Result<JsTsNetSolver, JsValue> {
        let (cfg, _, backend) = parse_tsnet_options(options, "TsNetSolver.fromProbabilities")?;
        let inner = Self::build_probabilities(probs, cfg, backend)?;
        Ok(Self::from_parts(inner, None))
    }

    #[wasm_bindgen(js_name = fromGraphPartialBfs)]
    pub fn from_graph_partial_bfs(
        graph: &JsGraph,
        options: &JsValue,
    ) -> Result<JsTsNetSolver, JsValue> {
        let (cfg, _, backend) = parse_tsnet_options(options, "TsNetSolver.fromGraphPartialBfs")?;
        let has_opts = check_options_arg(options, "TsNetSolver.fromGraphPartialBfs")?;
        let k_val = if has_opts {
            opt_usize_prop(options, "k", 15)?
        } else {
            15
        };
        let uni = if has_opts {
            opt_f64_prop(options, "uniformPerplexity", 15.0)?
        } else {
            15.0
        };
        let g = graph.inner();
        let inner = match backend {
            TsNetBackendChoice::Dim2(b) => TsNetSolver::<Layout2d<f32>, TsNetBackend2d>::from_graph_partial_bfs_with_backend(g, k_val, uni, cfg, b).map(TsNetInner::Dim2),
            TsNetBackendChoice::Dim3(b) => TsNetSolver::<Layout3d<f32>, TsNetBackend3d>::from_graph_partial_bfs_with_backend(g, k_val, uni, cfg, b).map(TsNetInner::Dim3),
            TsNetBackendChoice::DimN(b) => TsNetSolver::<LayoutNd<f32>, NeighborExact>::from_graph_partial_bfs_with_backend(g, k_val, uni, cfg, b).map(TsNetInner::DimN),
            TsNetBackendChoice::Manifold(b) => TsNetSolver::<ManifoldLayout2d<f32>, NeighborExact>::from_graph_partial_bfs_with_backend(g, k_val, uni, cfg, b).map(TsNetInner::Manifold),
        }.map_err(core_err_to_js)?;
        Ok(Self::from_parts(inner, None))
    }

    #[wasm_bindgen(getter, js_name = samplingMode)]
    pub fn sampling_mode(&self) -> Option<JsTwoHopSamplingMode> {
        self.sampling_mode.map(Into::into)
    }

    #[wasm_bindgen(js_name = lastFftStats)]
    pub fn last_fft_stats(&self) -> Option<JsFitFieldStats> {
        let st = match &self.inner {
            TsNetInner::Dim2(s) => s.last_fft_stats().cloned(),
            TsNetInner::Dim3(s) => s.last_fft_stats().cloned(),
            TsNetInner::DimN(s) => s.last_fft_stats().cloned(),
            TsNetInner::Manifold(s) => s.last_fft_stats().cloned(),
        };
        st.map(|inner| JsFitFieldStats { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn target(&self) -> TargetKind {
        match &self.inner {
            TsNetInner::Dim2(_) => TargetKind::Layout2d,
            TsNetInner::Dim3(_) => TargetKind::Layout3d,
            TsNetInner::DimN(_) => TargetKind::LayoutNd,
            TsNetInner::Manifold(_) => TargetKind::Manifold2d,
        }
    }

    #[wasm_bindgen(getter, js_name = resolvedBackend)]
    pub fn resolved_backend(&self) -> TsNetBackend {
        match &self.inner {
            TsNetInner::Dim2(s) => tsnet_resolved_backend_2d(s.backend()),
            TsNetInner::Dim3(s) => tsnet_resolved_backend_3d(s.backend()),
            TsNetInner::DimN(_) | TsNetInner::Manifold(_) => TsNetBackend::Exact,
        }
    }

    #[wasm_bindgen(getter)]
    pub fn backend(&self) -> TsNetBackend {
        self.resolved_backend()
    }

    #[wasm_bindgen(getter, js_name = kernelCompensation)]
    pub fn kernel_compensation(
        &self,
    ) -> Option<crate::pluggable_policies::JsKernelCompensationPolicy> {
        let kc = match &self.inner {
            TsNetInner::Dim2(s) => match s.backend() {
                TsNetBackend2d::FitFft(f) => Some(f.kernel_compensation()),
                TsNetBackend2d::LinearFft(f) => Some(f.kernel_compensation()),
                _ => None,
            },
            _ => None,
        };
        kc.map(|inner| crate::pluggable_policies::JsKernelCompensationPolicy { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn status(&self) -> SolverStatus {
        let st = match &self.inner {
            TsNetInner::Dim2(s) => s.status(),
            TsNetInner::Dim3(s) => s.status(),
            TsNetInner::DimN(s) => s.status(),
            TsNetInner::Manifold(s) => s.status(),
        };
        st.into()
    }

    #[wasm_bindgen(getter)]
    pub fn iteration(&self) -> usize {
        match &self.inner {
            TsNetInner::Dim2(s) => s.iteration(),
            TsNetInner::Dim3(s) => s.iteration(),
            TsNetInner::DimN(s) => s.iteration(),
            TsNetInner::Manifold(s) => s.iteration(),
        }
    }

    #[wasm_bindgen(getter, js_name = totalIterations)]
    pub fn total_iterations(&self) -> Option<usize> {
        match &self.inner {
            TsNetInner::Dim2(s) => s.total_iterations(),
            TsNetInner::Dim3(s) => s.total_iterations(),
            TsNetInner::DimN(s) => s.total_iterations(),
            TsNetInner::Manifold(s) => s.total_iterations(),
        }
    }

    #[wasm_bindgen(getter, js_name = isFinished)]
    pub fn is_finished(&self) -> bool {
        let st = match &self.inner {
            TsNetInner::Dim2(s) => s.status(),
            TsNetInner::Dim3(s) => s.status(),
            TsNetInner::DimN(s) => s.status(),
            TsNetInner::Manifold(s) => s.status(),
        };
        st.is_finished()
    }

    #[wasm_bindgen(getter, js_name = numNodes)]
    pub fn num_nodes(&self) -> usize {
        match &self.inner {
            TsNetInner::Dim2(s) => s.num_nodes(),
            TsNetInner::Dim3(s) => s.num_nodes(),
            TsNetInner::DimN(s) => s.num_nodes(),
            TsNetInner::Manifold(s) => s.num_nodes(),
        }
    }

    #[wasm_bindgen(getter, js_name = stageIndex)]
    pub fn stage_index(&self) -> usize {
        match &self.inner {
            TsNetInner::Dim2(s) => s.stage_index(),
            TsNetInner::Dim3(s) => s.stage_index(),
            TsNetInner::DimN(s) => s.stage_index(),
            TsNetInner::Manifold(s) => s.stage_index(),
        }
    }

    #[wasm_bindgen(getter, js_name = totalFft2dCalls)]
    pub fn total_fft_2d_calls(&self) -> f64 {
        match &self.inner {
            TsNetInner::Dim2(s) => s.total_fft_2d_calls() as f64,
            TsNetInner::Dim3(s) => s.total_fft_2d_calls() as f64,
            TsNetInner::DimN(s) => s.total_fft_2d_calls() as f64,
            TsNetInner::Manifold(s) => s.total_fft_2d_calls() as f64,
        }
    }

    #[wasm_bindgen(getter, js_name = currentStageLr)]
    pub fn current_stage_lr(&self) -> f64 {
        match &self.inner {
            TsNetInner::Dim2(s) => s.current_stage_lr(),
            TsNetInner::Dim3(s) => s.current_stage_lr(),
            TsNetInner::DimN(s) => s.current_stage_lr(),
            TsNetInner::Manifold(s) => s.current_stage_lr(),
        }
    }

    #[wasm_bindgen(getter, js_name = currentEffectiveLr)]
    pub fn current_effective_lr(&self) -> f64 {
        match &self.inner {
            TsNetInner::Dim2(s) => s.current_effective_lr(),
            TsNetInner::Dim3(s) => s.current_effective_lr(),
            TsNetInner::DimN(s) => s.current_effective_lr(),
            TsNetInner::Manifold(s) => s.current_effective_lr(),
        }
    }

    #[wasm_bindgen(getter, js_name = arnRestarts)]
    pub fn arn_restarts(&self) -> usize {
        match &self.inner {
            TsNetInner::Dim2(s) => s.arn_restarts(),
            TsNetInner::Dim3(s) => s.arn_restarts(),
            TsNetInner::DimN(s) => s.arn_restarts(),
            TsNetInner::Manifold(s) => s.arn_restarts(),
        }
    }

    #[wasm_bindgen(getter, js_name = lastVirialScale)]
    pub fn last_virial_scale(&self) -> f64 {
        match &self.inner {
            TsNetInner::Dim2(s) => s.last_virial_scale(),
            TsNetInner::Dim3(s) => s.last_virial_scale(),
            TsNetInner::DimN(s) => s.last_virial_scale(),
            TsNetInner::Manifold(s) => s.last_virial_scale(),
        }
    }

    #[wasm_bindgen(getter, js_name = amariAlpha)]
    pub fn amari_alpha(&self) -> Option<f64> {
        crate::tsnet_exag::amari_alpha_from_inner(&self.inner)
    }

    #[wasm_bindgen(getter, js_name = exaggerationSchedule)]
    pub fn exaggeration_schedule(&self) -> crate::tsnet_exag::JsExaggerationSchedulePolicy {
        crate::tsnet_exag::exag_schedule_from_inner(&self.inner)
    }

    #[wasm_bindgen(getter, js_name = releaseDamping)]
    pub fn release_damping(&self) -> crate::tsnet_exag::JsExaggerationReleasePolicy {
        crate::tsnet_exag::release_damping_from_inner(&self.inner)
    }
}

pub(crate) fn _keep_stage_import(_: TsNetStage) {}
