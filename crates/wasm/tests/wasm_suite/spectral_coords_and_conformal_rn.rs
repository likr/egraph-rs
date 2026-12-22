use crate::util;

use egraph_wasm::enums::{
    AmgCyclePolicy, SolverStatus, TsNetBackend, TwoHopSamplingMode, TwoHopScoringMode,
    TwoHopWeightingMode,
};
use egraph_wasm::linalg_amg_eigen::js_smallest_sym_laplacian_eigenpairs_amg;
use egraph_wasm::neighborhood_probs::{
    js_graph_12hop_row_normalized_probabilities,
    js_graph_12hop_row_normalized_probabilities_with_options,
};
use egraph_wasm::spectral_coords::{JsSpectralCoords, JsSpectralCoordsConfig, JsSpectralFilter};
use egraph_wasm::tsnet::JsTsNetSolver;
use egraph_wasm::tsnet_conformal::JsUnifiedMetricAnchor;
use egraph_wasm::tsnet_stages::JsTsNetStage;
use util::fixtures::{assert_layouts_bit_exact, enum_js, make_circle_layout, make_grid, make_opts};
use wasm_bindgen::JsValue;
use wasm_bindgen_test::*;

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
fn spectral_coords_filters_scaling_and_layouts() {
    let grid = make_grid(4, 5);
    let n = grid.num_nodes();
    let eig = js_smallest_sym_laplacian_eigenpairs_amg(
        &grid,
        &make_opts(&[
            ("nModes", JsValue::from_f64(5.0)),
            ("shift", JsValue::from_f64(0.0)),
            ("tol", JsValue::from_f64(1e-8)),
            ("maxIterations", JsValue::from_f64(80.0)),
            ("seed", JsValue::from_f64(42.0)),
            (
                "cyclePolicy",
                enum_js(AmgCyclePolicy::AlternatingKCycle as u32),
            ),
        ]),
    )
    .expect("amg eigenpairs");
    let l1 = eig.lambdas()[0];

    let bf = JsSpectralFilter::biharmonic_fractional(1.5, 0.2).unwrap();
    let dm = JsSpectralFilter::diffusion_map(2.0).unwrap();
    assert_eq!(bf.kind(), "biharmonicFractional");
    assert_eq!(bf.alpha(), Some(1.5));
    assert_eq!(bf.c_tau(), Some(0.2));
    assert_eq!(dm.kind(), "diffusionMap");
    assert_eq!(dm.time(), Some(2.0));

    for (filter, exp_w0) in [
        (JsSpectralFilter::koren(), 1.0),
        (JsSpectralFilter::resistance(), l1.powf(-0.5)),
        (bf, (l1.powf(1.5) + 0.2 * l1).powf(-0.5)),
        (dm, (-2.0 * l1).exp()),
    ] {
        let cfg = JsSpectralCoordsConfig::new(&make_opts(&[
            ("numModes", JsValue::from_f64(4.0)),
            ("filter", filter.into()),
            ("scaleOneHopMedian", JsValue::from_bool(true)),
        ]))
        .unwrap();
        let cfg_js: JsValue = cfg.into();
        let sc = JsSpectralCoords::from_eigenpairs(&eig, Some(&grid), &cfg_js).unwrap();
        assert_eq!(sc.num_nodes(), n);
        assert_eq!(sc.dim(), 4);
        assert_eq!(sc.coords().len(), n * 4);
        let rep = sc.report();
        assert_eq!(rep.requested_modes(), 4);
        assert_eq!(rep.used_modes(), 4);
        assert!((rep.filter_weights()[0] - exp_w0).abs() < 1e-12);
        let med = rep.raw_one_hop_median().unwrap();
        assert!((rep.applied_scale() * med - 1.0).abs() < 1e-12);
        let l2 = sc.to_layout_2d().unwrap();
        let lnd = sc.to_layout_nd().unwrap();
        assert_eq!(l2.len(), n);
        assert_eq!(lnd.dims(), 4);
        assert!(
            (sc.squared_distance(0.0, 1.0).unwrap() - sc.distance(0.0, 1.0).unwrap().powi(2)).abs()
                < 1e-12
        );
    }

    assert!(JsSpectralFilter::biharmonic_fractional(0.0, 0.2).is_err());
    assert!(JsSpectralFilter::diffusion_map(-1.0).is_err());
    assert!(
        JsSpectralCoords::from_eigenpairs(
            &eig,
            None,
            &make_opts(&[("scaleOneHopMedian", JsValue::from_bool(true))]),
        )
        .is_err()
    );
}

#[wasm_bindgen_test]
fn conformal_row_normalized_and_twohop_weighting_parity() {
    let grid = make_grid(4, 5);
    let n = grid.num_nodes();
    let probs = js_graph_12hop_row_normalized_probabilities(
        &grid,
        &make_opts(&[
            ("w2", JsValue::from_f64(0.5)),
            ("max2hopPerNode", JsValue::from_f64(8.0)),
            (
                "twoHopWeighting",
                enum_js(TwoHopWeightingMode::EmpiricalRandomWalk as u32),
            ),
            ("seed", JsValue::from_f64(42.0)),
        ]),
    )
    .unwrap();

    assert!(
        js_graph_12hop_row_normalized_probabilities_with_options(
            &grid,
            &make_opts(&[
                ("max2hopPerNode", JsValue::from_f64(8.0)),
                (
                    "mode",
                    enum_js(TwoHopSamplingMode::DegreeOrderedHubSuppressed as u32),
                ),
                (
                    "twoHopWeighting",
                    enum_js(TwoHopWeightingMode::EmpiricalRandomWalk as u32),
                ),
            ]),
        )
        .is_err()
    );

    let pivots = [0u32, 4, 10, 15, 19];
    let dist_f64 = bfs_pivot_table(&grid, &pivots);
    let piv_arr = js_sys::Uint32Array::from(pivots.as_slice());
    let dist_arr = js_sys::Float64Array::from(dist_f64.as_slice());
    let anchor = JsUnifiedMetricAnchor::from_f64_pivots(
        n as f64,
        &piv_arr.into(),
        &dist_arr.into(),
        &JsValue::UNDEFINED,
    )
    .unwrap();

    let stage = JsTsNetStage::new(
        &JsValue::from_f64(4.0),
        &make_opts(&[
            ("exaggeration", JsValue::from_f64(2.0)),
            ("lambdaMetric", JsValue::from_f64(0.25)),
        ]),
    )
    .unwrap();
    let stages = js_sys::Array::of1(&stage.into());
    let rn_opts = make_opts(&[
        ("w2", JsValue::from_f64(0.5)),
        ("max2hopPerNode", JsValue::from_f64(8.0)),
        (
            "twoHopScoring",
            enum_js(TwoHopScoringMode::UnnormalizedLogDegree as u32),
        ),
        (
            "twoHopWeighting",
            enum_js(TwoHopWeightingMode::EmpiricalRandomWalk as u32),
        ),
        ("stages", stages.clone().into()),
        ("backend", enum_js(TsNetBackend::Exact as u32)),
        ("seed", JsValue::from_f64(42.0)),
    ]);
    let prob_opts = make_opts(&[
        ("backend", enum_js(TsNetBackend::Exact as u32)),
        ("seed", JsValue::from_f64(42.0)),
    ]);

    let mut s_rn =
        JsTsNetSolver::from_graph_row_normalized_with_conformal(&grid, Some(&anchor), &rn_opts)
            .unwrap();
    let mut s_prob = JsTsNetSolver::from_probabilities_with_conformal(
        &probs,
        &stages.into(),
        &JsValue::NULL,
        Some(&anchor),
        &prob_opts,
    )
    .unwrap();
    let init = make_circle_layout(n, 1.0);
    let mut l_rn = init.clone();
    let mut l_prob = init;
    assert_eq!(s_rn.run_2d(&mut l_rn).unwrap(), SolverStatus::Completed);
    assert_eq!(s_prob.run_2d(&mut l_prob).unwrap(), SolverStatus::Completed);
    assert_layouts_bit_exact(&l_rn, &l_prob);
}
