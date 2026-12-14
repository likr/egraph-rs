//! Explicit-pair with hinges `SgdSolver.fromPairsWithHinges` constructor.

use egraph::core::{Layout2d, Layout3d, LayoutNd, ManifoldLayout2d};
use egraph::layout::SgdSolver;
use wasm_bindgen::prelude::*;

use crate::enums::TargetKind;
use crate::js_convert::{
    core_err_to_js, invalid_input_err, parse_f32_sequence, parse_non_negative_usize,
    parse_optional_f32_sequence, parse_u32_sequence,
};
use crate::js_options::{get_prop, is_plain_js_object};
use crate::sgd::{JsSgdSolver, SgdInner, parse_sgd_schedule_options};
use crate::sgd_schedule::default_inv_sq_weights_f32;

fn req_u32_prop(obj: &JsValue, key: &str, ctx: &str) -> Result<Vec<u32>, JsValue> {
    let val = get_prop(obj, key)?;
    if val.is_undefined() || val.is_null() {
        return Err(invalid_input_err(format!(
            "{ctx}: options.{key} is required"
        )));
    }
    parse_u32_sequence(&val, &format!("options.{key}"))
}

fn req_f32_prop(obj: &JsValue, key: &str, ctx: &str) -> Result<Vec<f32>, JsValue> {
    let val = get_prop(obj, key)?;
    if val.is_undefined() || val.is_null() {
        return Err(invalid_input_err(format!(
            "{ctx}: options.{key} is required"
        )));
    }
    parse_f32_sequence(&val, &format!("options.{key}"))
}

fn opt_f32_prop_seq(obj: &JsValue, key: &str) -> Result<Option<Vec<f32>>, JsValue> {
    let val = get_prop(obj, key)?;
    parse_optional_f32_sequence(&val, &format!("options.{key}"))
}

#[wasm_bindgen(js_class = SgdSolver)]
impl JsSgdSolver {
    /// Constructs an `SgdSolver` combining two-sided spring pairs and one-sided hinge pairs.
    ///
    /// `options` requires `{ springSrc, springTgt, springDij, hingeSrc, hingeTgt, hingeDij }` and
    /// optionally `{ springDji?, springWij?, springWji?, hingeDji?, hingeWij?, hingeWji?,
    /// target?, iterations?, eps?, kind?, stepScale?, maxMu?, seed? }`.
    #[wasm_bindgen(js_name = fromPairsWithHinges)]
    pub fn from_pairs_with_hinges(
        num_nodes: f64,
        options: &JsValue,
    ) -> Result<JsSgdSolver, JsValue> {
        let ctx = "SgdSolver.fromPairsWithHinges";
        let n = parse_non_negative_usize(num_nodes, "numNodes")?;
        if !is_plain_js_object(options) {
            return Err(invalid_input_err(format!(
                "{ctx}: options must be a plain object with springSrc, springTgt, springDij, hingeSrc, hingeTgt, hingeDij"
            )));
        }

        let spring_src = req_u32_prop(options, "springSrc", ctx)?;
        let spring_tgt = req_u32_prop(options, "springTgt", ctx)?;
        let spring_dij = req_f32_prop(options, "springDij", ctx)?;
        let hinge_src = req_u32_prop(options, "hingeSrc", ctx)?;
        let hinge_tgt = req_u32_prop(options, "hingeTgt", ctx)?;
        let hinge_dij = req_f32_prop(options, "hingeDij", ctx)?;

        let (sched, seed_u64, target) = parse_sgd_schedule_options(options, ctx)?;
        let max_mu = sched.max_mu;

        let spring_dji = opt_f32_prop_seq(options, "springDji")?;
        let spring_wij = opt_f32_prop_seq(options, "springWij")?;
        let spring_wji = opt_f32_prop_seq(options, "springWji")?;
        let hinge_dji = opt_f32_prop_seq(options, "hingeDji")?;
        let hinge_wij = opt_f32_prop_seq(options, "hingeWij")?;
        let hinge_wji = opt_f32_prop_seq(options, "hingeWji")?;

        let s_dji = spring_dji.unwrap_or_else(|| spring_dij.clone());
        let s_wij_none = spring_wij.is_none();
        let s_wij = spring_wij.unwrap_or_else(|| default_inv_sq_weights_f32(&spring_dij));
        let s_wji = spring_wji.unwrap_or_else(|| {
            if s_wij_none {
                default_inv_sq_weights_f32(&s_dji)
            } else {
                s_wij.clone()
            }
        });
        let h_dji = hinge_dji.unwrap_or_else(|| hinge_dij.clone());
        let h_wij_none = hinge_wij.is_none();
        let h_wij = hinge_wij.unwrap_or_else(|| default_inv_sq_weights_f32(&hinge_dij));
        let h_wji = hinge_wji.unwrap_or_else(|| {
            if h_wij_none {
                default_inv_sq_weights_f32(&h_dji)
            } else {
                h_wij.clone()
            }
        });

        let inner = match target {
            TargetKind::Layout2d => SgdInner::Dim2(
                SgdSolver::<Layout2d<f32>>::from_pairs_with_hinges(
                    n,
                    &spring_src,
                    &spring_tgt,
                    &spring_dij,
                    &s_dji,
                    &s_wij,
                    &s_wji,
                    &hinge_src,
                    &hinge_tgt,
                    &hinge_dij,
                    &h_dji,
                    &h_wij,
                    &h_wji,
                    sched,
                    seed_u64,
                )
                .map_err(core_err_to_js)?,
            ),
            TargetKind::Layout3d => SgdInner::Dim3(
                SgdSolver::<Layout3d<f32>>::from_pairs_with_hinges(
                    n,
                    &spring_src,
                    &spring_tgt,
                    &spring_dij,
                    &s_dji,
                    &s_wij,
                    &s_wji,
                    &hinge_src,
                    &hinge_tgt,
                    &hinge_dij,
                    &h_dji,
                    &h_wij,
                    &h_wji,
                    sched,
                    seed_u64,
                )
                .map_err(core_err_to_js)?,
            ),
            TargetKind::LayoutNd => SgdInner::DimN(
                SgdSolver::<LayoutNd<f32>>::from_pairs_with_hinges(
                    n,
                    &spring_src,
                    &spring_tgt,
                    &spring_dij,
                    &s_dji,
                    &s_wij,
                    &s_wji,
                    &hinge_src,
                    &hinge_tgt,
                    &hinge_dij,
                    &h_dji,
                    &h_wij,
                    &h_wji,
                    sched,
                    seed_u64,
                )
                .map_err(core_err_to_js)?,
            ),
            TargetKind::Manifold2d => SgdInner::Manifold(
                SgdSolver::<ManifoldLayout2d<f32>>::from_pairs_with_hinges(
                    n,
                    &spring_src,
                    &spring_tgt,
                    &spring_dij,
                    &s_dji,
                    &s_wij,
                    &s_wji,
                    &hinge_src,
                    &hinge_tgt,
                    &hinge_dij,
                    &h_dji,
                    &h_wij,
                    &h_wji,
                    sched,
                    seed_u64,
                )
                .map_err(core_err_to_js)?,
            ),
        };
        Ok(Self::from_schedule_and_inner(max_mu, inner))
    }
}
