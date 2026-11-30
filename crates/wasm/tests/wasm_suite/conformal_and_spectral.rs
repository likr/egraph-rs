use crate::util;

use egraph_wasm::enums::{FieldRepulsionBackend, SolverStatus, TargetKind, TsNetBackend};
use egraph_wasm::ib_umap::JsIbUmapSolver;
use egraph_wasm::ib_umap_damping::JsIbUmapHubDamping;
use egraph_wasm::layout_buffers::JsLayout2d;
use egraph_wasm::linalg_amg_eigen::js_smallest_sym_laplacian_eigenpairs_amg;
use egraph_wasm::mds_generators::{JsPivotMds, JsRdMds};
use egraph_wasm::neighborhood_knn::js_graph_12hop_row_normalized_probabilities;
use egraph_wasm::sgd::JsSgdSolver;
use egraph_wasm::tsnet::JsTsNetSolver;
use egraph_wasm::tsnet_conformal::{
    JsFieldRepulsionKernel, JsMetricAnchorWeighting, JsUnifiedMetricAnchor,
    js_extract_1hop_tether_weights,
};
use egraph_wasm::tsnet_stages::JsTsNetStage;
use util::fixtures::{assert_layouts_bit_exact, enum_js, make_circle_layout, make_grid, make_opts};
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_test::*;

fn assert_err_code(err: &JsValue, expected: &str) {
    let code = js_sys::Reflect::get(err, &JsValue::from_str("code"))
        .ok()
        .and_then(|v| v.as_string());
    assert_eq!(code.as_deref(), Some(expected), "unexpected error: {err:?}");
}

fn bfs_pivot_table(grid: &egraph_wasm::csr_graph::JsGraph, pivots: &[u32]) -> Vec<f64> {
    let n = grid.num_nodes();
    let mut out = Vec::with_capacity(pivots.len() * n);
    for &p in pivots {
        let dists = egraph_wasm::metrics_geometry::js_bfs_single_source(grid, p as f64, None)
            .expect("bfs_single_source");
        out.extend_from_slice(&dists);
    }
    out
}

#[wasm_bindgen_test]
fn pivot_mds_from_pivot_distances_report_and_ortmann() {
    let grid = make_grid(4, 5);
    let n = grid.num_nodes();
    let pivots = [0u32, 4, 10, 15, 19];
    let dist_f64 = bfs_pivot_table(&grid, &pivots);
    let dist_u16: Vec<u16> = dist_f64.iter().map(|&d| d as u16).collect();
    let dist_u8: Vec<u8> = dist_f64.iter().map(|&d| d as u8).collect();

    let f64_arr = js_sys::Float64Array::from(dist_f64.as_slice());
    let u16_arr = js_sys::Uint16Array::from(dist_u16.as_slice());
    let u8_arr = js_sys::Uint8Array::from(dist_u8.as_slice());
    let opts = make_opts(&[
        ("target", enum_js(TargetKind::Layout2d as u32)),
        ("seed", JsValue::from_f64(42.0)),
    ]);

    let gen_f64 =
        JsPivotMds::from_pivot_distances(&f64_arr.into(), n as f64, pivots.len() as f64, &opts)
            .expect("from_pivot_distances f64");
    let res_f64 = gen_f64
        .generate_with_report(None)
        .expect("generateWithReport f64");
    let rep_f64 = res_f64.report();
    assert!(rep_f64.embeddability_2d() > 0.5 && rep_f64.embeddability_2d() <= 1.0);
    assert!(
        (rep_f64.explained_variance_ratio(2.0).unwrap() - rep_f64.embeddability_2d()).abs() < 1e-12
    );

    let gen_u8 = JsPivotMds::from_pivot_distances(
        &u8_arr.clone().into(),
        n as f64,
        pivots.len() as f64,
        &opts,
    )
    .expect("from_pivot_distances u8");
    let res_u8 = gen_u8
        .generate_with_report(None)
        .expect("generateWithReport u8");
    assert_eq!(
        res_u8.report().eigenvalues().len(),
        rep_f64.eigenvalues().len()
    );

    // Passing a graph to a fromPivotDistances instance must fail fast.
    let err = gen_f64.generate(Some(&grid)).unwrap_err();
    assert_err_code(&err, "InvalidInput");

    // Ortmann sparse stress from u16/u8/f64 pivots.
    let piv_arr = js_sys::Uint32Array::from(pivots.as_slice());
    let sgd_opts = make_opts(&[
        ("iterations", JsValue::from_f64(10.0)),
        ("seed", JsValue::from_f64(7.0)),
    ]);
    let mut s_u16 = JsSgdSolver::ortmann_sparse_stress_from_pivots(
        &grid,
        &piv_arr.clone().into(),
        &u16_arr.into(),
        &sgd_opts,
    )
    .expect("ortmann u16");
    let mut s_u8 = JsSgdSolver::ortmann_sparse_stress_from_pivots(
        &grid,
        &piv_arr.into(),
        &u8_arr.into(),
        &sgd_opts,
    )
    .expect("ortmann u8");
    let mut l1 = make_circle_layout(n, 1.0);
    let mut l2 = l1.clone();
    assert_eq!(s_u16.run_2d(&mut l1).unwrap(), SolverStatus::Completed);
    assert_eq!(s_u8.run_2d(&mut l2).unwrap(), SolverStatus::Completed);
    assert_layouts_bit_exact(&l1, &l2);
}

#[wasm_bindgen_test]
fn amg_davidson_and_ib_umap_hub_damping_and_conformal_tsnet() {
    let grid = make_grid(5, 5);
    let n = grid.num_nodes();

    let eig_opts = make_opts(&[
        ("nModes", JsValue::from_f64(3.0)),
        ("tol", JsValue::from_f64(1e-4)),
        ("maxIterations", JsValue::from_f64(40.0)),
        ("seed", JsValue::from_f64(42.0)),
    ]);
    let eig = js_smallest_sym_laplacian_eigenpairs_amg(&grid, &eig_opts).expect("amg davidson");
    assert_eq!(eig.num_modes(), 3);
    assert_eq!(eig.lambdas().len(), 3);
    assert!(eig.lambdas().iter().all(|v| v.is_finite() && *v > 0.0));

    let probs =
        js_graph_12hop_row_normalized_probabilities(&grid, &JsValue::UNDEFINED).expect("probs");

    // IbUmap hub damping modes + hubEta accessor.
    let mode_med = JsIbUmapHubDamping::median_row_sum();
    let umap_opts = make_opts(&[
        ("backend", enum_js(FieldRepulsionBackend::Exact as u32)),
        ("iterations", JsValue::from_f64(5.0)),
        ("hubDampingMode", mode_med.into()),
        (
            "normalizeAttractionByMedianRowSum",
            JsValue::from_bool(true),
        ),
        ("repulsiveEps", JsValue::from_f64(0.1)),
    ]);
    let mut umap =
        JsIbUmapSolver::from_fuzzy_set(&probs, &JsValue::UNDEFINED, &umap_opts).expect("ibumap");
    assert_eq!(umap.hub_eta().len(), n);
    let mut layout = make_circle_layout(n, 1.0);
    assert_eq!(umap.run(&mut layout).unwrap(), SolverStatus::Completed);
    assert!(layout.is_all_finite());

    // Conformal TsNet with tether weights, UnifiedMetricAnchor (u16), and ScreenedCauchy.
    let tether_opts = make_opts(&[("degreeExponent", JsValue::from_f64(2.0))]);
    let tether = js_extract_1hop_tether_weights(&grid, &probs, &tether_opts).expect("tether");
    assert_eq!(tether.len(), probs.nnz());

    let pivots = [0u32, 4, 12, 20, 24];
    let dist_u16: Vec<u16> = bfs_pivot_table(&grid, &pivots)
        .into_iter()
        .map(|d| d as u16)
        .collect();
    let piv_arr = js_sys::Uint32Array::from(pivots.as_slice());
    let dist_arr = js_sys::Uint16Array::from(dist_u16.as_slice());
    let w_rel = JsMetricAnchorWeighting::relative_long_range_gated(0.25, 2.0).unwrap();
    let anchor_opts = make_opts(&[
        ("numAnchorPivots", JsValue::from_f64(4.0)),
        ("weighting", w_rel.into()),
    ]);
    let anchor = JsUnifiedMetricAnchor::from_hop_pivots(
        n as f64,
        &piv_arr.into(),
        &dist_arr.into(),
        &anchor_opts,
    )
    .expect("anchor");
    assert_eq!(anchor.num_nodes(), n);
    assert_eq!(anchor.pivots().len(), 4);

    let stage_opts = make_opts(&[
        ("exaggeration", JsValue::from_f64(2.0)),
        ("lambdaMetric", JsValue::from_f64(0.25)),
        ("coercive1hop", JsValue::from_f64(0.5)),
        ("spring1hop", JsValue::from_f64(0.1)),
        ("springDeadzone", JsValue::from_f64(0.2)),
    ]);
    let stage = JsTsNetStage::new(&JsValue::from_f64(6.0), &stage_opts).expect("stage");
    let stages = js_sys::Array::of1(&stage.into());
    let kernel = JsFieldRepulsionKernel::screened_cauchy(0.35, Some(2.0)).unwrap();
    let ts_opts = make_opts(&[
        ("backend", enum_js(TsNetBackend::LinearFft as u32)),
        ("repulsionKernel", kernel.into()),
        ("finalLrFloor", JsValue::from_f64(0.25)),
        ("alphaUpdateInterval", JsValue::from_f64(2.0)),
    ]);
    let tether_arr = js_sys::Float32Array::from(tether.as_slice());
    let mut ts = JsTsNetSolver::from_probabilities_with_conformal(
        &probs,
        &stages.into(),
        &tether_arr.into(),
        Some(&anchor),
        &ts_opts,
    )
    .expect("conformal tsnet");
    let mut l_ts = JsLayout2d::init(n as f64, &JsValue::UNDEFINED, None).unwrap();
    assert_eq!(ts.run_2d(&mut l_ts).unwrap(), SolverStatus::Completed);
    assert!(l_ts.is_all_finite());

    // Reject snake_case policy kinds, unsigned hop arrays in fromF64Pivots, and bad PivotMds shapes eagerly.
    let bad_damping = make_opts(&[("kind", JsValue::from_str("median_row_sum"))]);
    let bad_umap_opts = make_opts(&[("hubDampingMode", bad_damping.into())]);
    assert_err_code(
        &JsIbUmapSolver::from_fuzzy_set(&probs, &JsValue::UNDEFINED, &bad_umap_opts).unwrap_err(),
        "InvalidInput",
    );

    let bad_kernel = make_opts(&[
        ("kind", JsValue::from_str("generalized_cauchy")),
        ("gamma", JsValue::from_f64(1.5)),
    ]);
    let bad_ts_opts = make_opts(&[("repulsionKernel", bad_kernel.into())]);
    let stage2 = JsTsNetStage::new(&JsValue::from_f64(2.0), &JsValue::UNDEFINED).unwrap();
    let stages2 = js_sys::Array::of1(&stage2.into());
    assert_err_code(
        &JsTsNetSolver::from_probabilities_with_conformal(
            &probs,
            &stages2.into(),
            &JsValue::NULL,
            None,
            &bad_ts_opts,
        )
        .unwrap_err(),
        "InvalidInput",
    );

    let u8_buf = js_sys::Uint8Array::from(&[0u8, 1, 254, 255, 255, 254, 1, 0][..]);
    let p2 = js_sys::Uint32Array::from(&[0u32, 3][..]);
    assert_err_code(
        &JsUnifiedMetricAnchor::from_f64_pivots(
            4.0,
            &p2.into(),
            &u8_buf.into(),
            &JsValue::UNDEFINED,
        )
        .unwrap_err(),
        "InvalidInput",
    );

    let short_u8 = js_sys::Uint8Array::from(&[0u8, 1, 2, 3][..]);
    assert_err_code(
        &JsPivotMds::from_pivot_distances(&short_u8.into(), 4.0, 2.0, &JsValue::UNDEFINED)
            .unwrap_err(),
        "DimensionMismatch",
    );
    let nan_f64 = js_sys::Float64Array::from(&[0.0, f64::NAN, 1.0, 2.0][..]);
    assert_err_code(
        &JsPivotMds::from_pivot_distances(&nan_f64.into(), 4.0, 1.0, &JsValue::UNDEFINED)
            .unwrap_err(),
        "NonFiniteValue",
    );
}

fn read_layout_coords(layout_js: &JsValue) -> Vec<f32> {
    let fn_val = js_sys::Reflect::get(layout_js, &JsValue::from_str("copyCoords"))
        .expect("copyCoords property");
    let func = fn_val
        .dyn_into::<js_sys::Function>()
        .expect("copyCoords function");
    let res = func.call0(layout_js).expect("copyCoords call");
    js_sys::Float32Array::from(res).to_vec()
}

#[wasm_bindgen_test]
fn rd_mds_from_eigenpairs_parity_and_validation() {
    let grid = make_grid(4, 5);
    let n = grid.num_nodes();
    let eig_opts = make_opts(&[
        ("nModes", JsValue::from_f64(3.0)),
        ("tol", JsValue::from_f64(1e-10)),
        ("seed", JsValue::from_f64(42.0)),
    ]);
    let eig = js_smallest_sym_laplacian_eigenpairs_amg(&grid, &eig_opts).expect("amg eigenpairs");
    let lams_arr: JsValue = js_sys::Float64Array::from(eig.lambdas().as_slice()).into();
    let vecs_arr: JsValue = js_sys::Float64Array::from(eig.vectors().as_slice()).into();
    let inv_arr: JsValue = js_sys::Float64Array::from(eig.inv_sqrt_deg().as_slice()).into();

    let opts_3d = make_opts(&[
        ("target", enum_js(TargetKind::Layout3d as u32)),
        ("seed", JsValue::from_f64(42.0)),
    ]);
    let ref_val = JsRdMds::new(&opts_3d)
        .expect("RdMds::new")
        .generate(Some(&grid))
        .expect("RdMds::generate(graph)");
    let eig_gen = JsRdMds::from_eigenpairs(&lams_arr, &vecs_arr, &inv_arr, &opts_3d)
        .expect("RdMds::fromEigenpairs");
    let eig_val = eig_gen
        .generate(None)
        .expect("RdMds::fromEigenpairs.generate()");

    let ref_coords = read_layout_coords(&ref_val);
    let eig_coords = read_layout_coords(&eig_val);
    assert_eq!(ref_coords.len(), n * 3);
    assert_eq!(eig_coords.len(), n * 3);
    for col in 0..3 {
        let mut max_pos = 0.0_f32;
        let mut max_neg = 0.0_f32;
        for row in 0..n {
            let r = ref_coords[row * 3 + col];
            let e = eig_coords[row * 3 + col];
            max_pos = max_pos.max((r - e).abs());
            max_neg = max_neg.max((r + e).abs());
        }
        assert!(max_pos.min(max_neg) < 1e-5, "col {col} diff too large");
    }

    // degreeNormalize=false with omitted invSqrtDeg (options as 3rd arg or after null)
    let opts_nd = make_opts(&[
        ("target", enum_js(TargetKind::LayoutNd as u32)),
        ("dims", JsValue::from_f64(2.0)),
        ("degreeNormalize", JsValue::from_bool(false)),
        ("targetStd", JsValue::from_f64(1.0)),
    ]);
    let nd_a = JsRdMds::from_eigenpairs(&lams_arr, &vecs_arr, &opts_nd, &JsValue::UNDEFINED)
        .expect("fromEigenpairs options as 3rd arg")
        .generate(None)
        .expect("generate nd_a");
    let nd_b = JsRdMds::from_eigenpairs(&lams_arr, &vecs_arr, &JsValue::NULL, &opts_nd)
        .expect("fromEigenpairs null invSqrtDeg")
        .generate(None)
        .expect("generate nd_b");
    let c_a = read_layout_coords(&nd_a);
    let c_b = read_layout_coords(&nd_b);
    assert_eq!(c_a.len(), n * 2);
    assert!(c_a.iter().all(|v| v.is_finite()));
    assert_eq!(c_a, c_b);

    // Boundary n=0 and numModes=0 cases
    let empty_f64: JsValue = js_sys::Float64Array::new_with_length(0).into();
    let two_zeros: JsValue = js_sys::Float64Array::from(&[0.0, 0.0][..]).into();
    let l_empty = JsRdMds::from_eigenpairs(&two_zeros, &empty_f64, &empty_f64, &JsValue::UNDEFINED)
        .expect("n=0 numModes=2")
        .generate(None)
        .expect("generate empty");
    assert!(read_layout_coords(&l_empty).is_empty());

    let opts_zero_modes = make_opts(&[
        ("degreeNormalize", JsValue::from_bool(false)),
        ("numNodes", JsValue::from_f64(3.0)),
    ]);
    let l_zero_modes = JsRdMds::from_eigenpairs(
        &empty_f64,
        &empty_f64,
        &opts_zero_modes,
        &JsValue::UNDEFINED,
    )
    .expect("numNodes=3 numModes=0")
    .generate(None)
    .expect("generate zero modes");
    assert_eq!(read_layout_coords(&l_zero_modes), vec![0.0; 6]);

    // Graph vs eigenpairs dispatch mismatches
    assert_err_code(&eig_gen.generate(Some(&grid)).unwrap_err(), "InvalidInput");
    assert_err_code(
        &JsRdMds::new(&opts_3d).unwrap().generate(None).unwrap_err(),
        "InvalidInput",
    );

    // Eager construction validation failures
    assert_err_code(
        &JsRdMds::from_eigenpairs(&lams_arr, &vecs_arr, &opts_nd, &opts_nd).unwrap_err(),
        "InvalidInput",
    );
    let set_val: JsValue = js_sys::Set::new(&JsValue::UNDEFINED).into();
    assert_err_code(
        &JsRdMds::from_eigenpairs(&set_val, &vecs_arr, &inv_arr, &JsValue::UNDEFINED).unwrap_err(),
        "InvalidInput",
    );
    assert_err_code(
        &JsRdMds::from_eigenpairs(
            &lams_arr,
            &vecs_arr,
            &inv_arr,
            &make_opts(&[("target", enum_js(TargetKind::Manifold2d as u32))]),
        )
        .unwrap_err(),
        "UnsupportedOperation",
    );
    assert_err_code(
        &JsRdMds::from_eigenpairs(
            &lams_arr,
            &vecs_arr,
            &inv_arr,
            &make_opts(&[
                ("target", enum_js(TargetKind::LayoutNd as u32)),
                ("dims", JsValue::from_f64(0.0)),
            ]),
        )
        .unwrap_err(),
        "InvalidInput",
    );
    assert_err_code(
        &JsRdMds::from_eigenpairs(
            &lams_arr,
            &vecs_arr,
            &inv_arr,
            &make_opts(&[
                ("target", enum_js(TargetKind::Layout2d as u32)),
                ("dims", JsValue::from_f64(3.0)),
            ]),
        )
        .unwrap_err(),
        "DimensionMismatch",
    );
    assert_err_code(
        &JsRdMds::from_eigenpairs(
            &lams_arr,
            &vecs_arr,
            &inv_arr,
            &make_opts(&[("eigEps", JsValue::from_f64(-1.0))]),
        )
        .unwrap_err(),
        "InvalidInput",
    );
    assert_err_code(
        &JsRdMds::from_eigenpairs(
            &lams_arr,
            &vecs_arr,
            &inv_arr,
            &make_opts(&[("targetStd", JsValue::from_f64(1e40))]),
        )
        .unwrap_err(),
        "NonFiniteValue",
    );
    assert_err_code(
        &JsRdMds::from_eigenpairs(&lams_arr, &vecs_arr, &JsValue::NULL, &JsValue::UNDEFINED)
            .unwrap_err(),
        "InvalidInput",
    );
    let short_lams: JsValue = js_sys::Float64Array::from(&eig.lambdas()[..2]).into();
    assert_err_code(
        &JsRdMds::from_eigenpairs(&short_lams, &vecs_arr, &inv_arr, &JsValue::UNDEFINED)
            .unwrap_err(),
        "DimensionMismatch",
    );
    let nan_lams: JsValue = js_sys::Float64Array::from(&[f64::NAN, 1.0, 2.0][..]).into();
    assert_err_code(
        &JsRdMds::from_eigenpairs(&nan_lams, &vecs_arr, &inv_arr, &JsValue::UNDEFINED).unwrap_err(),
        "NonFiniteValue",
    );
}
