//! Canonical paper preset constructors (`rnTsnet`, `rnTsnetFast`, `graphTsne`, `lTsnet`)
//! and coarse-to-fine `stageTwoHopCaps` validation for `TsNetSolver`.

use egraph::core::{Layout2d, Layout3d, LayoutNd, ManifoldLayout2d};
use egraph::layout::{
    TsNetConfig, TsNetSolver,
    neighbor::{Exact as NeighborExact, TsNetBackend2d, TsNetBackend3d},
};
use egraph::neighborhood::TwoHopSamplingMode;
use wasm_bindgen::prelude::*;

use crate::csr_graph::JsGraph;
use crate::js_convert::{core_err_to_js, invalid_input_err, parse_non_negative_usize};
use crate::js_options::{check_options_arg, get_prop, opt_f64_prop};
use crate::tsnet::{JsTsNetSolver, TsNetInner};
use crate::tsnet_options::{
    TsNetBackendChoice, opt_override_usize_prop, parse_tsnet_options_with_base,
};

fn cap_rank(cap: Option<usize>) -> usize {
    cap.unwrap_or(usize::MAX)
}

pub(crate) fn apply_stage_two_hop_caps(
    options: &JsValue,
    cfg: &mut TsNetConfig,
    max_2hop: &mut Option<usize>,
) -> Result<(), JsValue> {
    if options.is_undefined() || options.is_null() {
        return Ok(());
    }
    let caps_val = get_prop(options, "stageTwoHopCaps")?;
    if caps_val.is_undefined() || caps_val.is_null() {
        return Ok(());
    }
    if caps_val.is_string()
        || !caps_val.is_object()
        || caps_val.is_instance_of::<js_sys::Set>()
        || caps_val.is_instance_of::<js_sys::Map>()
    {
        return Err(invalid_input_err(
            "stageTwoHopCaps must be an array or iterable of (number | null)",
        ));
    }
    let iter = js_sys::try_iter(&caps_val)
        .map_err(|err| invalid_input_err(format!("failed to iterate stageTwoHopCaps: {err:?}")))?
        .ok_or_else(|| {
            invalid_input_err("stageTwoHopCaps must be an array or iterable of (number | null)")
        })?;
    let mut caps: Vec<Option<usize>> = Vec::with_capacity(cfg.stages.len());
    for item_res in iter {
        let item = item_res
            .map_err(|err| invalid_input_err(format!("failed to read stageTwoHopCaps: {err:?}")))?;
        if item.is_null() {
            caps.push(None);
        } else if item.is_undefined() {
            return Err(invalid_input_err(
                "stageTwoHopCaps entries must be non-negative integers or null",
            ));
        } else {
            let num = item.as_f64().ok_or_else(|| {
                invalid_input_err("stageTwoHopCaps entries must be non-negative integers or null")
            })?;
            caps.push(Some(parse_non_negative_usize(num, "stageTwoHopCaps")?));
        }
    }
    if caps.len() != cfg.stages.len() {
        return Err(invalid_input_err(format!(
            "stageTwoHopCaps length ({}) must match stages length ({})",
            caps.len(),
            cfg.stages.len()
        )));
    }
    if caps.is_empty() {
        return Ok(());
    }
    for pair in caps.windows(2) {
        if cap_rank(pair[0]) > cap_rank(pair[1]) {
            return Err(invalid_input_err(
                "stageTwoHopCaps must be monotonically non-decreasing (coarse <= fine)",
            ));
        }
    }

    let mut distinct: Vec<Option<usize>> = Vec::with_capacity(3);
    for &c in &caps {
        if distinct.last() != Some(&c) {
            distinct.push(c);
        }
    }
    if distinct.len() > 2 {
        return Err(invalid_input_err(
            "stageTwoHopCaps supports at most 2 distinct cap levels (coarse and fine)",
        ));
    }

    let (coarse_cap, fine_cap) = if distinct.len() == 1 {
        (None, distinct[0])
    } else {
        (distinct[0], distinct[1])
    };

    let explicit_max_2hop = !get_prop(options, "max2hopPerNode")?.is_undefined();
    let explicit_coarse_max_2hop = !get_prop(options, "coarseMax2hopPerNode")?.is_undefined();
    if explicit_max_2hop && *max_2hop != fine_cap {
        return Err(invalid_input_err(format!(
            "max2hopPerNode ({max_2hop:?}) conflicts with final stageTwoHopCaps entry ({fine_cap:?})"
        )));
    }
    if explicit_coarse_max_2hop && cfg.coarse_max_2hop_per_node != coarse_cap {
        return Err(invalid_input_err(format!(
            "coarseMax2hopPerNode ({:?}) conflicts with coarse stageTwoHopCaps entry ({coarse_cap:?})",
            cfg.coarse_max_2hop_per_node
        )));
    }

    *max_2hop = fine_cap;
    cfg.coarse_max_2hop_per_node = coarse_cap;
    for (stage, cap) in cfg.stages.iter_mut().zip(caps) {
        stage.use_coarse_2hop = coarse_cap.is_some() && cap == coarse_cap;
    }
    cfg.validate().map_err(core_err_to_js)?;
    Ok(())
}

fn build_rn_tsnet_inner(
    graph: &JsGraph,
    options: &JsValue,
    ctx: &str,
    base_cfg: TsNetConfig,
) -> Result<JsTsNetSolver, JsValue> {
    let (mut cfg, _, backend) = parse_tsnet_options_with_base(options, ctx, base_cfg)?;
    let mut w2 = 0.5_f64;
    let mut max_2hop = Some(256_usize);
    if check_options_arg(options, ctx)? {
        w2 = opt_f64_prop(options, "w2", w2)?;
        max_2hop = opt_override_usize_prop(options, "max2hopPerNode", max_2hop)?;
    }
    apply_stage_two_hop_caps(options, &mut cfg, &mut max_2hop)?;
    let g = graph.inner();
    let inner = match backend {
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
        TsNetBackendChoice::Manifold(b) => {
            TsNetSolver::<ManifoldLayout2d<f32>, NeighborExact>::rn_tsnet_with_options_and_backend(
                g, w2, max_2hop, cfg, b,
            )
            .map(TsNetInner::Manifold)
        }
    }
    .map_err(core_err_to_js)?;
    Ok(JsTsNetSolver::from_parts(
        inner,
        Some(TwoHopSamplingMode::TwoStepRandomWalk),
    ))
}

#[wasm_bindgen(js_class = TsNetSolver)]
impl JsTsNetSolver {
    /// Constructs a canonical `RN-tsNET` solver using row-normalized 1+2-hop probabilities,
    /// Stage-1 learning-rate warmup (`25` steps), and step-norm clipping (`2.0`).
    #[wasm_bindgen(js_name = rnTsnet)]
    pub fn rn_tsnet(graph: &JsGraph, options: &JsValue) -> Result<JsTsNetSolver, JsValue> {
        build_rn_tsnet_inner(
            graph,
            options,
            "TsNetSolver.rnTsnet",
            TsNetConfig::rn_tsnet(),
        )
    }

    /// Constructs a fast coarse-to-fine `RN-tsNET` solver (`500` iterations across `(125, 125, 250)`
    /// stages, `lr = N / 2`, `finalLrFloor = 0.02`, and `coarseMax2hopPerNode = 64` active on
    /// Stages 0..1).
    #[wasm_bindgen(js_name = rnTsnetFast)]
    pub fn rn_tsnet_fast(graph: &JsGraph, options: &JsValue) -> Result<JsTsNetSolver, JsValue> {
        build_rn_tsnet_inner(
            graph,
            options,
            "TsNetSolver.rnTsnetFast",
            TsNetConfig::rn_tsnet_fast(),
        )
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

    /// Constructs an `L-tsNET` V1 solver using Partial BFS $k$-NN
    /// ($k = \min(120, n - 1)$), two 250-iteration stages (`exaggeration = 12.0/1.0`,
    /// `momentum = 0.5/0.8`, `lambdaR = 0.0/0.6`), fixed base learning rate `200.0`,
    /// Jacobs adaptive gains enabled, and `maxStepNorm = 5.0`.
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
