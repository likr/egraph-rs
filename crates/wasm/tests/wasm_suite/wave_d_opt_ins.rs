use crate::util;

use egraph_wasm::csr_graph::JsGraph;
use egraph_wasm::enums::{SolverStatus, TsNetBackend};
use egraph_wasm::neighborhood_bridge_comp::{
    JsBridgeCompConfig, js_apply_escape_gated_bridge_compensation_with_config,
};
use egraph_wasm::neighborhood_knn::js_graph_row_normalized_probabilities;
use egraph_wasm::stress_kamada::JsStressMajorizationSolver;
use egraph_wasm::stress_sparsification::JsStressSparsificationPolicy;
use egraph_wasm::tsnet::JsTsNetSolver;
use egraph_wasm::tsnet_exag::{
    JsExaggerationReleasePolicy, JsExaggerationSchedulePolicy, js_compute_critical_exaggeration,
    js_critically_damped_release_step,
};
use util::fixtures::{enum_js, make_circle_layout, make_grid, make_opts};
use wasm_bindgen::JsValue;
use wasm_bindgen_test::*;

fn make_double_barbell() -> JsGraph {
    let mut edges = Vec::new();
    for base in [0u32, 4u32] {
        for i in 0..4 {
            for j in (i + 1)..4 {
                edges.push(base + i);
                edges.push(base + j);
            }
        }
    }
    edges.extend_from_slice(&[3, 4, 2, 5]);
    JsGraph::from_edge_list(8.0, &edges, None, &JsValue::from_bool(false), Some(true))
        .expect("double barbell")
}

#[wasm_bindgen_test]
fn wave_d_opt_in_policies_and_solvers() {
    // 1. BridgeCompConfig rEffMin + applyEscapeGatedBridgeCompensationWithConfig
    let db = make_double_barbell();
    let cfg_def = JsBridgeCompConfig::new(&JsValue::UNDEFINED).unwrap();
    assert!(cfg_def.r_eff_min().is_none());
    let cfg_reff = JsBridgeCompConfig::new(&make_opts(&[
        ("bTarget", JsValue::from_f64(0.5)),
        ("maxMult", JsValue::from_f64(12.0)),
        ("rEffMin", JsValue::from_f64(0.5)),
    ]))
    .unwrap();
    assert_eq!(cfg_reff.r_eff_min(), Some(0.5));
    assert!(JsBridgeCompConfig::new(&make_opts(&[("rEffMin", JsValue::from_f64(0.0))])).is_err());

    let mut p_base = js_graph_row_normalized_probabilities(&db).unwrap();
    let mut p_reff = js_graph_row_normalized_probabilities(&db).unwrap();
    let rep_base = js_apply_escape_gated_bridge_compensation_with_config(
        &mut p_base,
        &db,
        &JsValue::UNDEFINED,
    )
    .unwrap();
    let rep_reff =
        js_apply_escape_gated_bridge_compensation_with_config(&mut p_reff, &db, &cfg_reff.into())
            .unwrap();
    assert_eq!(rep_base.total_bridges(), 0);
    assert!(rep_reff.boosted_bridges() > 0);

    // 2. ExaggerationSchedulePolicy, ExaggerationReleasePolicy, amariAlpha, helpers
    let grid = make_grid(4, 4);
    let probs = js_graph_row_normalized_probabilities(&grid).unwrap();
    let alpha_crit = js_compute_critical_exaggeration(&grid, &probs).unwrap();
    assert!(alpha_crit.is_finite() && alpha_crit > 0.0);

    let step = js_critically_damped_release_step(4.0, 0.0, 1.0, 0.5, 1.0).unwrap();
    assert_eq!(step.len(), 2);
    assert!(step[0] >= 1.0 && step[0] < 4.0);
    assert!(step[1] < 0.0);
    assert!(js_critically_damped_release_step(4.0, 0.0, 1.0, -0.1, 1.0).is_err());

    let es = JsExaggerationSchedulePolicy::spectral_below_critical(Some(0.15)).unwrap();
    assert_eq!(es.kind(), "spectralBelowCritical");
    assert_eq!(es.margin(), Some(0.15));
    assert!(JsExaggerationSchedulePolicy::spectral_below_critical(Some(1.0)).is_err());

    let rd = JsExaggerationReleasePolicy::critically_damped_zeta_one();
    assert_eq!(rd.kind(), "criticallyDampedZetaOne");

    assert!(
        JsTsNetSolver::new(&grid, &make_opts(&[("amariAlpha", JsValue::from_f64(1.0))]),).is_err()
    );

    let mut ts = JsTsNetSolver::rn_tsnet(
        &grid,
        &make_opts(&[
            ("backend", enum_js(TsNetBackend::LinearFft as u32)),
            (
                "stageIterations",
                js_sys::Array::of3(
                    &JsValue::from_f64(2.0),
                    &JsValue::from_f64(2.0),
                    &JsValue::from_f64(2.0),
                )
                .into(),
            ),
            ("amariAlpha", JsValue::from_f64(0.5)),
            ("exaggerationSchedule", es.into()),
            ("releaseDamping", rd.into()),
            ("seed", JsValue::from_f64(42.0)),
        ]),
    )
    .unwrap();
    assert_eq!(ts.amari_alpha(), Some(0.5));
    assert_eq!(ts.exaggeration_schedule().kind(), "spectralBelowCritical");
    assert_eq!(ts.release_damping().kind(), "criticallyDampedZetaOne");

    let mut lay_ts = make_circle_layout(16, 0.5);
    assert_eq!(ts.run_2d(&mut lay_ts).unwrap(), SolverStatus::Completed);
    assert!(lay_ts.is_all_finite());

    // 3. StressSparsificationPolicy on StressMajorizationSolver
    let sp = JsStressSparsificationPolicy::dual_leverage(&make_opts(&[
        ("epsilon", JsValue::from_f64(0.25)),
        ("seed", JsValue::from_f64(9.0)),
    ]))
    .unwrap();
    assert_eq!(sp.kind(), "dualLeverage");
    assert_eq!(sp.epsilon(), Some(0.25));
    assert_eq!(sp.seed(), Some(9));
    assert!(
        JsStressSparsificationPolicy::dual_leverage(&make_opts(&[(
            "epsilon",
            JsValue::from_f64(1.0)
        )]))
        .is_err()
    );

    let mut stress = JsStressMajorizationSolver::new(
        &grid,
        &make_opts(&[
            ("maxIterations", JsValue::from_f64(8.0)),
            ("sparsification", sp.into()),
        ]),
    )
    .unwrap();
    let mut lay_st = make_circle_layout(16, 0.5);
    assert_eq!(stress.run_2d(&mut lay_st).unwrap(), SolverStatus::Completed);
    assert!(lay_st.is_all_finite());
}
