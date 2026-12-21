use crate::util;

use egraph_wasm::csr_graph::JsGraph;
use egraph_wasm::enums::{SolverStatus, TargetKind, TsNetBackend};
use egraph_wasm::neighborhood_bridge_comp::{
    JsBridgeCompConfig, js_apply_escape_gated_bridge_compensation, js_build_escape_tether_weights,
    js_find_tarjan_bridges,
};
use egraph_wasm::neighborhood_knn::js_graph_12hop_row_normalized_probabilities;
use egraph_wasm::tsnet::JsTsNetSolver;
use egraph_wasm::tsnet_precond::{
    JsFieldAccelPolicy, JsScaleNormalizedPolishConfig, js_evr2_gamma_target,
    js_evr2_gated_bsm_schedule,
};
use util::fixtures::{enum_js, make_circle_layout, make_grid, make_opts};
use wasm_bindgen::JsValue;
use wasm_bindgen_test::*;

fn make_barbell(c1: u32, c2: u32) -> JsGraph {
    let mut edges = Vec::new();
    for i in 0..c1 {
        for j in (i + 1)..c1 {
            edges.push(i);
            edges.push(j);
        }
    }
    for i in c1..(c1 + c2) {
        for j in (i + 1)..(c1 + c2) {
            edges.push(i);
            edges.push(j);
        }
    }
    edges.push(c1 - 1);
    edges.push(c1);
    JsGraph::from_edge_list((c1 + c2) as f64, &edges, None, &JsValue::UNDEFINED, None)
        .expect("barbell")
}

#[wasm_bindgen_test]
fn wasm_bridge_compensation_and_tether_weights() {
    let mesh = make_grid(6, 6);
    assert!(js_find_tarjan_bridges(&mesh).is_empty());
    let mut p_mesh =
        js_graph_12hop_row_normalized_probabilities(&mesh, &JsValue::UNDEFINED).expect("probs");
    let orig_vals = p_mesh.values();
    let rep_mesh = js_apply_escape_gated_bridge_compensation(
        &mut p_mesh,
        &mesh,
        &make_opts(&[
            ("bTarget", JsValue::from_f64(0.5)),
            ("maxMult", JsValue::from_f64(12.0)),
        ]),
    )
    .expect("bridge comp mesh");
    assert_eq!(rep_mesh.total_bridges(), 0);
    assert_eq!(rep_mesh.boosted_bridges(), 0);
    assert_eq!(rep_mesh.max_applied_mult(), 1.0);
    assert_eq!(p_mesh.values(), orig_vals);

    let barb = make_barbell(10, 10);
    let bridges = js_find_tarjan_bridges(&barb);
    assert_eq!(bridges.len(), 1);
    assert_eq!(
        (bridges[0].u(), bridges[0].v(), bridges[0].small_side()),
        (9, 10, 10)
    );

    let mut p_barb =
        js_graph_12hop_row_normalized_probabilities(&barb, &JsValue::UNDEFINED).expect("probs");
    let rep_barb = js_apply_escape_gated_bridge_compensation(
        &mut p_barb,
        &barb,
        &make_opts(&[
            ("bTarget", JsValue::from_f64(0.2)),
            ("maxMult", JsValue::from_f64(12.0)),
        ]),
    )
    .expect("bridge comp barb");
    assert_eq!(rep_barb.total_bridges(), 1);
    assert_eq!(rep_barb.boosted_bridges(), 1);
    assert!(rep_barb.max_applied_mult() > 1.0);

    let tw = js_build_escape_tether_weights(
        &p_barb,
        &barb,
        &make_opts(&[
            ("bThresh", JsValue::from_f64(0.1)),
            ("maxW", JsValue::from_f64(0.4)),
        ]),
    )
    .expect("tether weights");
    assert_eq!(tw.len(), p_barb.nnz());
    assert!(tw.iter().copied().fold(0.0f32, f32::max) > 0.0);
}

#[wasm_bindgen_test]
fn wasm_tsnet_secant_arn_polish_and_evr2() {
    let legacy = JsFieldAccelPolicy::legacy_jacobs();
    assert_eq!(legacy.kind(), "legacyJacobs");
    assert!(!legacy.virial_init());

    let bcheb = JsFieldAccelPolicy::csafe_bcheb5_arn(&JsValue::UNDEFINED).expect("bcheb");
    assert_eq!(bcheb.kind(), "csafeBchebArn");
    assert_eq!(bcheb.k_cheb(), Some(5));
    assert!(bcheb.virial_init());

    let polish = JsScaleNormalizedPolishConfig::new(&make_opts(&[
        ("attrB", JsValue::from_f64(1.5)),
        ("gammaEnd", JsValue::from_f64(1.4)),
        ("polishFrac", JsValue::from_f64(0.2)),
    ]))
    .expect("polish");
    assert!((polish.attr_b() - 1.5).abs() < 1e-12);

    let sched = js_evr2_gated_bsm_schedule(0.75, &JsValue::UNDEFINED).expect("sched");
    assert!((sched.gate() - 1.0).abs() < 1e-12);
    assert!((sched.lambda_s1() - 0.25).abs() < 1e-12);
    assert!((js_evr2_gamma_target(0.70).expect("gamma") - 1.6).abs() < 1e-12);

    let barb = make_barbell(10, 10);
    let init = make_circle_layout(20, 1.0);
    let stage_iters: JsValue = js_sys::Array::of3(
        &JsValue::from_f64(10.0),
        &JsValue::from_f64(10.0),
        &JsValue::from_f64(10.0),
    )
    .into();
    let ap_plain = make_opts(&[
        ("kind", JsValue::from_str("csafeBchebArn")),
        ("kCheb", JsValue::from_f64(5.0)),
        ("lambda0", JsValue::from_f64(0.04)),
        ("virialInit", JsValue::from_bool(true)),
    ]);
    let pol_plain = make_opts(&[
        ("attrB", JsValue::from_f64(1.5)),
        ("gammaEnd", JsValue::from_f64(1.4)),
        ("polishFrac", JsValue::from_f64(0.2)),
    ]);

    for backend in [
        TsNetBackend::Exact,
        TsNetBackend::FitFft,
        TsNetBackend::LinearFft,
    ] {
        let opts = make_opts(&[
            ("backend", enum_js(backend as u32)),
            ("stageIterations", stage_iters.clone()),
            ("accelPolicy", ap_plain.clone().into()),
            ("scaleNormalizedPolish", pol_plain.clone().into()),
            ("seed", JsValue::from_f64(7.0)),
        ]);
        let mut solver = JsTsNetSolver::rn_tsnet_fast(&barb, &opts).expect("rnTsnetFast");
        let mut layout = init.clone();
        assert_eq!(solver.run_2d(&mut layout).unwrap(), SolverStatus::Completed);
        assert!(layout.is_all_finite());
        assert!(solver.last_virial_scale() > 0.0);
        let _restarts = solver.arn_restarts();
    }

    // Non-2D rejected for secant ARN
    let bad_opts = make_opts(&[
        ("target", enum_js(TargetKind::Layout3d as u32)),
        ("backend", enum_js(TsNetBackend::Exact as u32)),
        ("accelPolicy", ap_plain.into()),
    ]);
    assert!(JsTsNetSolver::pure_2hop(&barb, &bad_opts).is_err());
}

#[wasm_bindgen_test]
fn wasm_factorized_bridge_comp_config_and_tsnet_integration() {
    let bc_def = JsBridgeCompConfig::new(&JsValue::UNDEFINED).expect("default BridgeCompConfig");
    assert!((bc_def.b_target() - 0.5).abs() < 1e-12);
    assert!((bc_def.max_mult() - 12.0).abs() < 1e-12);
    let bc_bad = make_opts(&[("bTarget", JsValue::from_f64(0.0))]);
    assert!(JsBridgeCompConfig::new(&bc_bad).is_err());

    let mesh = make_grid(6, 6);
    let init_mesh = make_circle_layout(36, 1.0);
    let stage_iters: JsValue = js_sys::Array::of3(
        &JsValue::from_f64(6.0),
        &JsValue::from_f64(6.0),
        &JsValue::from_f64(6.0),
    )
    .into();
    let bc_plain = make_opts(&[
        ("bTarget", JsValue::from_f64(0.5)),
        ("maxMult", JsValue::from_f64(12.0)),
    ]);
    let opts_no_bc = make_opts(&[
        ("backend", enum_js(TsNetBackend::LinearFft as u32)),
        ("stageIterations", stage_iters.clone()),
        ("seed", JsValue::from_f64(11.0)),
    ]);
    let opts_with_bc = make_opts(&[
        ("backend", enum_js(TsNetBackend::LinearFft as u32)),
        ("stageIterations", stage_iters.clone()),
        ("bridgeComp", bc_plain.clone().into()),
        ("seed", JsValue::from_f64(11.0)),
    ]);
    let mut s_no = JsTsNetSolver::rn_tsnet(&mesh, &opts_no_bc).expect("rnTsnet no bc");
    let mut s_bc = JsTsNetSolver::rn_tsnet(&mesh, &opts_with_bc).expect("rnTsnet with bc");
    let mut l_no = init_mesh.clone();
    let mut l_bc = init_mesh;
    assert_eq!(s_no.run_2d(&mut l_no).unwrap(), SolverStatus::Completed);
    assert_eq!(s_bc.run_2d(&mut l_bc).unwrap(), SolverStatus::Completed);
    assert_eq!(l_no.copy_coords(), l_bc.copy_coords());

    let barb = make_barbell(10, 10);
    let mut l_barb = make_circle_layout(20, 1.0);
    let opts_barb = make_opts(&[
        ("backend", enum_js(TsNetBackend::FitFft as u32)),
        ("stageIterations", stage_iters),
        ("bridgeComp", bc_plain.into()),
        ("seed", JsValue::from_f64(11.0)),
    ]);
    let mut s_barb = JsTsNetSolver::rn_tsnet_fast(&barb, &opts_barb).expect("rnTsnetFast barb");
    assert_eq!(s_barb.run_2d(&mut l_barb).unwrap(), SolverStatus::Completed);
    assert!(l_barb.is_all_finite());
}
