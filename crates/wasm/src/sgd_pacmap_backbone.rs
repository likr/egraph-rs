//! Inner target variants and coarse-backbone result container for `PacmapGraphSolver`.

use egraph::core::{Layout2d, Layout3d, LayoutNd, ManifoldLayout2d};
use egraph::layout::{PacmapGraphSolver, pacmap_graph_with_backbone};
use wasm_bindgen::prelude::*;

use crate::coarsen_backbone::{JsCoarseBackboneResult, parse_coarse_backbone_config};
use crate::csr_graph::JsGraph;
use crate::enums::TargetKind;
use crate::js_convert::{core_err_to_js, unsupported_err};
use crate::js_options::{
    check_options_arg, opt_bool_prop, opt_target_kind, parse_pacmap_graph_config,
};
use crate::layout_buffers::JsLayout2d;
use crate::sgd_pacmap::JsPacmapGraphSolver;

#[derive(Debug, Clone)]
pub(crate) enum PacmapInner {
    Dim2(PacmapGraphSolver<Layout2d<f32>>),
    Dim3(PacmapGraphSolver<Layout3d<f32>>),
    DimN(PacmapGraphSolver<LayoutNd<f32>>),
    Manifold(PacmapGraphSolver<ManifoldLayout2d<f32>>),
}

pub(crate) fn target_from_options(options: &JsValue, ctx: &str) -> Result<TargetKind, JsValue> {
    if check_options_arg(options, ctx)? {
        opt_target_kind(options, ctx)
    } else {
        Ok(TargetKind::Layout2d)
    }
}

pub(crate) fn solver_flags_from_options(
    options: &JsValue,
    ctx: &str,
) -> Result<(bool, bool), JsValue> {
    if check_options_arg(options, ctx)? {
        let smooth = opt_bool_prop(options, "smoothPhase3MnDecay", false)?;
        let reset = opt_bool_prop(options, "resetAdamOnPhase", false)?;
        Ok((smooth, reset))
    } else {
        Ok((false, false))
    }
}

/// Result of `PacmapGraphSolver.withBackbone`.
#[wasm_bindgen(js_name = PacmapBackboneResult)]
#[derive(Debug, Clone)]
pub struct JsPacmapBackboneResult {
    pub(crate) solver: JsPacmapGraphSolver,
    pub(crate) fine_layout: JsLayout2d,
    pub(crate) backbone: JsCoarseBackboneResult,
}

#[wasm_bindgen(js_class = PacmapBackboneResult)]
impl JsPacmapBackboneResult {
    /// Returns the initialized `PacmapGraphSolver`.
    pub fn solver(&self) -> JsPacmapGraphSolver {
        self.solver.clone()
    }

    /// Returns the area-reserved fine-level initial `Layout2d` (`f32`).
    #[wasm_bindgen(js_name = fineLayout)]
    pub fn fine_layout(&self) -> JsLayout2d {
        self.fine_layout.clone()
    }

    /// Returns the underlying `CoarseBackboneResult` (`coarseLayout`, `coarseGraph`, `stats`, etc.).
    pub fn backbone(&self) -> JsCoarseBackboneResult {
        self.backbone.clone()
    }
}

pub(crate) fn build_pacmap_with_backbone(
    graph: &JsGraph,
    options: &JsValue,
) -> Result<JsPacmapBackboneResult, JsValue> {
    let target = target_from_options(options, "PacmapGraphSolver.withBackbone")?;
    if target != TargetKind::Layout2d {
        return Err(unsupported_err(
            "PacmapGraphSolver.withBackbone only supports target 'layout2d'",
        ));
    }
    let pm_cfg = parse_pacmap_graph_config(options, "PacmapGraphSolver.withBackbone")?;
    let bb_cfg = parse_coarse_backbone_config(options, "PacmapGraphSolver.withBackbone")?;
    let (solver, fine_layout, backbone) =
        pacmap_graph_with_backbone::<f32, f32>(graph.inner(), pm_cfg, &bb_cfg)
            .map_err(core_err_to_js)?;
    Ok(JsPacmapBackboneResult {
        solver: JsPacmapGraphSolver {
            inner: PacmapInner::Dim2(solver),
            locked_manifold: None,
        },
        fine_layout: JsLayout2d::from_layout2d(&fine_layout),
        backbone: JsCoarseBackboneResult::from_core(backbone)?,
    })
}
