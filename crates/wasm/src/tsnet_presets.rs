//! Canonical paper preset constructors (`rnTsnet`, `graphTsne`, `lTsnet`) for `TsNetSolver`.

use egraph::core::{Layout2d, Layout3d, LayoutNd, ManifoldLayout2d};
use egraph::layout::{
    TsNetConfig, TsNetSolver,
    neighbor::{Exact as NeighborExact, TsNetBackend2d, TsNetBackend3d},
};
use egraph::neighborhood::TwoHopSamplingMode;
use wasm_bindgen::prelude::*;

use crate::csr_graph::JsGraph;
use crate::js_convert::core_err_to_js;
use crate::js_options::{check_options_arg, opt_f64_prop};
use crate::tsnet::{JsTsNetSolver, TsNetInner};
use crate::tsnet_options::{
    TsNetBackendChoice, opt_override_usize_prop, parse_tsnet_options_with_base,
};

#[wasm_bindgen(js_class = TsNetSolver)]
impl JsTsNetSolver {
    /// Constructs a canonical `RN-tsNET` solver using row-normalized 1+2-hop probabilities,
    /// Stage-1 learning-rate warmup (`25` steps), and step-norm clipping (`2.0`).
    #[wasm_bindgen(js_name = rnTsnet)]
    pub fn rn_tsnet(graph: &JsGraph, options: &JsValue) -> Result<JsTsNetSolver, JsValue> {
        let (cfg, _, backend) =
            parse_tsnet_options_with_base(options, "TsNetSolver.rnTsnet", TsNetConfig::rn_tsnet())?;
        let mut w2 = 0.5_f64;
        let mut max_2hop = Some(256_usize);
        if check_options_arg(options, "TsNetSolver.rnTsnet")? {
            w2 = opt_f64_prop(options, "w2", w2)?;
            max_2hop = opt_override_usize_prop(options, "max2hopPerNode", max_2hop)?;
        }
        let g = graph.inner();
        let inner =
            match backend {
                TsNetBackendChoice::Dim2(b) => {
                    TsNetSolver::<Layout2d<f32>, TsNetBackend2d>::rn_tsnet_with_options_and_backend(
                        g, w2, max_2hop, cfg, b,
                    )
                    .map(TsNetInner::Dim2)
                }
                TsNetBackendChoice::Dim3(b) => {
                    TsNetSolver::<Layout3d<f32>, TsNetBackend3d>::rn_tsnet_with_options_and_backend(
                        g, w2, max_2hop, cfg, b,
                    )
                    .map(TsNetInner::Dim3)
                }
                TsNetBackendChoice::DimN(b) => {
                    TsNetSolver::<LayoutNd<f32>, NeighborExact>::rn_tsnet_with_options_and_backend(
                        g, w2, max_2hop, cfg, b,
                    )
                    .map(TsNetInner::DimN)
                }
                TsNetBackendChoice::Manifold(b) => TsNetSolver::<
                    ManifoldLayout2d<f32>,
                    NeighborExact,
                >::rn_tsnet_with_options_and_backend(
                    g, w2, max_2hop, cfg, b
                )
                .map(TsNetInner::Manifold),
            }
            .map_err(core_err_to_js)?;
        Ok(Self::from_parts(
            inner,
            Some(TwoHopSamplingMode::TwoStepRandomWalk),
        ))
    }

    /// Constructs a `graph t-SNE` ($w_2 = 0$) solver using exact 1-hop row-normalized
    /// affinities with Stage-1 learning-rate warmup (`25` steps) and step-norm clipping (`2.0`).
    #[wasm_bindgen(js_name = graphTsne)]
    pub fn graph_tsne(graph: &JsGraph, options: &JsValue) -> Result<JsTsNetSolver, JsValue> {
        let (cfg, _, backend) = parse_tsnet_options_with_base(
            options,
            "TsNetSolver.graphTsne",
            TsNetConfig::graph_tsne(),
        )?;
        let g = graph.inner();
        let inner = match backend {
            TsNetBackendChoice::Dim2(b) => {
                TsNetSolver::<Layout2d<f32>, TsNetBackend2d>::graph_tsne_with_backend(g, cfg, b)
                    .map(TsNetInner::Dim2)
            }
            TsNetBackendChoice::Dim3(b) => {
                TsNetSolver::<Layout3d<f32>, TsNetBackend3d>::graph_tsne_with_backend(g, cfg, b)
                    .map(TsNetInner::Dim3)
            }
            TsNetBackendChoice::DimN(b) => {
                TsNetSolver::<LayoutNd<f32>, NeighborExact>::graph_tsne_with_backend(g, cfg, b)
                    .map(TsNetInner::DimN)
            }
            TsNetBackendChoice::Manifold(b) => {
                TsNetSolver::<ManifoldLayout2d<f32>, NeighborExact>::graph_tsne_with_backend(
                    g, cfg, b,
                )
                .map(TsNetInner::Manifold)
            }
        }
        .map_err(core_err_to_js)?;
        Ok(Self::from_parts(inner, None))
    }

    /// Constructs a classic two-stage `L-tsNET` solver using Partial BFS $k$-NN
    /// ($k = \min(120, n - 1)$), fixed base learning rate `200.0`, and stage-2 repulsion
    /// ($\lambda_r = 0.6$).
    #[wasm_bindgen(js_name = lTsnet)]
    pub fn l_tsnet(graph: &JsGraph, options: &JsValue) -> Result<JsTsNetSolver, JsValue> {
        let (cfg, _, backend) =
            parse_tsnet_options_with_base(options, "TsNetSolver.lTsnet", TsNetConfig::l_tsnet())?;
        let g = graph.inner();
        let inner = match backend {
            TsNetBackendChoice::Dim2(b) => {
                TsNetSolver::<Layout2d<f32>, TsNetBackend2d>::l_tsnet_with_backend(g, cfg, b)
                    .map(TsNetInner::Dim2)
            }
            TsNetBackendChoice::Dim3(b) => {
                TsNetSolver::<Layout3d<f32>, TsNetBackend3d>::l_tsnet_with_backend(g, cfg, b)
                    .map(TsNetInner::Dim3)
            }
            TsNetBackendChoice::DimN(b) => {
                TsNetSolver::<LayoutNd<f32>, NeighborExact>::l_tsnet_with_backend(g, cfg, b)
                    .map(TsNetInner::DimN)
            }
            TsNetBackendChoice::Manifold(b) => {
                TsNetSolver::<ManifoldLayout2d<f32>, NeighborExact>::l_tsnet_with_backend(g, cfg, b)
                    .map(TsNetInner::Manifold)
            }
        }
        .map_err(core_err_to_js)?;
        Ok(Self::from_parts(inner, None))
    }
}
