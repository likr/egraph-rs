use crate::util;

use egraph_wasm::dog_varadhan::js_compute_regularized_dog_varadhan_landmarks;
use egraph_wasm::enums::{ForceBackend, InterpolationOrder, TsNetBackend};
use egraph_wasm::gumap::JsGuMapSolver;
use egraph_wasm::ib_umap::JsIbUmapSolver;
use egraph_wasm::layout_buffers::JsLayout2d;
use egraph_wasm::linalg_spectral::js_classical_mds_2d;
use egraph_wasm::neighborhood_knn::{js_build_pure_2hop_knn, js_partial_bfs_knn};
use egraph_wasm::sgd::JsSgdSolver;
use egraph_wasm::t_fdp::JsTFdpSolver;
use egraph_wasm::tsnet::JsTsNetSolver;
use util::fixtures::{
    assert_layouts_bit_exact, enum_js, make_circle_layout, make_grid, make_opts, make_path_graph,
};
use wasm_bindgen::JsValue;
use wasm_bindgen_test::*;

#[wasm_bindgen_test]
fn solvers_fft_stats_dog_and_ab_getters() {
    let grid = make_grid(4, 4);
    let init = js_classical_mds_2d(&grid).unwrap();

    // TsNetSolver.fromGraphPartialBfs + lastFftStats + short FFT options
    let ts_opts = make_opts(&[
        ("k", JsValue::from_f64(8.0)),
        ("uniformPerplexity", JsValue::from_f64(6.0)),
        ("backend", enum_js(TsNetBackend::FitFft as u32)),
        (
            "stageIterations",
            js_sys::Array::of3(
                &JsValue::from_f64(2.0),
                &JsValue::from_f64(2.0),
                &JsValue::from_f64(2.0),
            )
            .into(),
        ),
        ("intervals", JsValue::from_f64(1.0)),
        (
            "interpolationOrder",
            enum_js(InterpolationOrder::Bilinear as u32),
        ),
        ("minGridDim", JsValue::from_f64(16.0)),
        ("maxGridDim", JsValue::from_f64(64.0)),
        ("seed", JsValue::from_f64(42.0)),
    ]);
    let mut ts = JsTsNetSolver::from_graph_partial_bfs(&grid, &ts_opts).unwrap();
    let mut l_ts = init.clone();
    assert!(ts.last_fft_stats().is_none());
    ts.run_2d(&mut l_ts).unwrap();
    let fft_stats = ts.last_fft_stats().expect("lastFftStats after FFT run");
    assert!(fft_stats.total_fft_2d_calls() > 0.0);
    assert!(fft_stats.particle_forward_ffts() > 0.0);

    // TFdpSolver.fromKnn accepting a KnnGraph instance directly
    let knn = js_build_pure_2hop_knn(&grid).unwrap().knn();
    let tfdp_opts = make_opts(&[
        ("backend", enum_js(ForceBackend::Exact as u32)),
        ("iterations", JsValue::from_f64(4.0)),
        ("seed", JsValue::from_f64(42.0)),
    ]);
    let mut tfdp = JsTFdpSolver::from_knn(
        &JsValue::from(knn.clone()),
        &tfdp_opts,
        &JsValue::UNDEFINED,
        &JsValue::UNDEFINED,
    )
    .unwrap();
    let mut l_tfdp = init.clone();
    tfdp.run_2d(&mut l_tfdp).unwrap();
    assert!(l_tfdp.is_all_finite());

    // SgdSolver.dogStats + optional fromPairs args
    let mut sgd = JsSgdSolver::sparse_barrier_dog(
        &grid,
        &make_opts(&[
            ("iterations", JsValue::from_f64(5.0)),
            ("seed", JsValue::from_f64(42.0)),
        ]),
    )
    .unwrap();
    let d_stats = sgd.dog_stats().expect("dogStats from sparseBarrierDog");
    assert!(d_stats.degree() > 0);
    assert!(d_stats.t2() > d_stats.t1() && d_stats.t1() > 0.0);
    let mut l_sgd = init;
    sgd.run_2d(&mut l_sgd).unwrap();

    let mut pairs_opt = JsSgdSolver::from_pairs(
        2.0,
        &[0],
        &[1],
        &[1.5],
        &make_opts(&[("iterations", JsValue::from_f64(4.0))]),
    )
    .unwrap();
    let mut l2 = JsLayout2d::from_coords(&[0.0, 0.0, 0.5, 0.0]).unwrap();
    pairs_opt.run_2d(&mut l2).unwrap();
    assert!(l2.is_all_finite());

    // GuMapSolver.fromGraphDog minDegree/jlDim + fromFuzzySet sigmaIters/sigmaTolerance
    let path = make_path_graph(6);
    let gm_pos = JsGuMapSolver::from_graph_dog(
        &path,
        &make_opts(&[
            ("iterations", JsValue::from_f64(5.0)),
            ("seed", JsValue::from_f64(42.0)),
            ("minDegree", JsValue::from_f64(2.0)),
            ("jlDim", JsValue::from_f64(8.0)),
        ]),
    )
    .unwrap();
    assert!(gm_pos.num_edges() > 0);
    let gm_ab = gm_pos.ab();
    assert_eq!(gm_ab.len(), 2);
    assert!((gm_ab[0] - gm_pos.a()).abs() < 1e-12);
    assert!((gm_ab[1] - gm_pos.b()).abs() < 1e-12);

    let ib = JsIbUmapSolver::new(
        &grid,
        &make_opts(&[
            ("backend", enum_js(ForceBackend::Exact as u32)),
            ("iterations", JsValue::from_f64(3.0)),
            ("minDegree", JsValue::from_f64(1.0)),
            ("jlDim", JsValue::from_f64(8.0)),
        ]),
    )
    .unwrap();
    let ib_ab = ib.ab();
    assert_eq!(ib_ab.len(), 2);
    assert!((ib_ab[0] - ib.a()).abs() < 1e-12);
    assert!((ib_ab[1] - ib.b()).abs() < 1e-12);

    // Default degree in computeRegularizedDogVaradhanLandmarks matches adaptive degree >= 40
    let lm_def = js_compute_regularized_dog_varadhan_landmarks(&grid, &JsValue::UNDEFINED).unwrap();
    assert_eq!(lm_def.num_nodes(), 16);
}

#[wasm_bindgen_test]
fn tsnet_from_knn_and_partial_bfs_default_15_and_no_dog_aliases() {
    // 1. TsNetSolver.fromKnn defaults uniformPerplexity = 15.0;
    //    TsNetSolver.fromGraphPartialBfs defaults k = 15, uniformPerplexity = 15.0.
    let g40 = make_grid(5, 8);
    let init40 = make_circle_layout(40, 1.0);
    let knn35 = js_partial_bfs_knn(&g40, Some(35.0), &JsValue::from_f64(42.0)).unwrap();

    for (opts_def, opts_15, opts_30) in [
        (
            JsValue::UNDEFINED,
            make_opts(&[("uniformPerplexity", JsValue::from_f64(15.0))]),
            make_opts(&[("uniformPerplexity", JsValue::from_f64(30.0))]),
        ),
        (
            make_opts(&[("seed", JsValue::from_f64(7.0))]).into(),
            make_opts(&[
                ("uniformPerplexity", JsValue::from_f64(15.0)),
                ("seed", JsValue::from_f64(7.0)),
            ]),
            make_opts(&[
                ("uniformPerplexity", JsValue::from_f64(30.0)),
                ("seed", JsValue::from_f64(7.0)),
            ]),
        ),
    ] {
        let mut s_def = JsTsNetSolver::from_knn(&knn35, &opts_def).unwrap();
        let mut s_15 = JsTsNetSolver::from_knn(&knn35, &opts_15).unwrap();
        let mut s_30 = JsTsNetSolver::from_knn(&knn35, &opts_30).unwrap();
        let mut l_def = init40.clone();
        let mut l_15 = init40.clone();
        let mut l_30 = init40.clone();
        s_def.step_2d(&mut l_def).unwrap();
        s_15.step_2d(&mut l_15).unwrap();
        s_30.step_2d(&mut l_30).unwrap();
        assert_layouts_bit_exact(&l_def, &l_15);
        assert_ne!(l_def.inner().as_slice(), l_30.inner().as_slice());
    }

    for (opts_def, opts_15, opts_30) in [
        (
            JsValue::UNDEFINED,
            make_opts(&[
                ("k", JsValue::from_f64(15.0)),
                ("uniformPerplexity", JsValue::from_f64(15.0)),
            ]),
            make_opts(&[
                ("k", JsValue::from_f64(30.0)),
                ("uniformPerplexity", JsValue::from_f64(30.0)),
            ]),
        ),
        (
            make_opts(&[("seed", JsValue::from_f64(7.0))]).into(),
            make_opts(&[
                ("k", JsValue::from_f64(15.0)),
                ("uniformPerplexity", JsValue::from_f64(15.0)),
                ("seed", JsValue::from_f64(7.0)),
            ]),
            make_opts(&[
                ("k", JsValue::from_f64(30.0)),
                ("uniformPerplexity", JsValue::from_f64(30.0)),
                ("seed", JsValue::from_f64(7.0)),
            ]),
        ),
    ] {
        let mut s_def = JsTsNetSolver::from_graph_partial_bfs(&g40, &opts_def).unwrap();
        let mut s_15 = JsTsNetSolver::from_graph_partial_bfs(&g40, &opts_15).unwrap();
        let mut s_30 = JsTsNetSolver::from_graph_partial_bfs(&g40, &opts_30).unwrap();
        let mut l_def = init40.clone();
        let mut l_15 = init40.clone();
        let mut l_30 = init40.clone();
        s_def.step_2d(&mut l_def).unwrap();
        s_15.step_2d(&mut l_15).unwrap();
        s_30.step_2d(&mut l_30).unwrap();
        assert_layouts_bit_exact(&l_def, &l_15);
        assert_ne!(l_def.inner().as_slice(), l_30.inner().as_slice());
    }

    // 2. Removed dog* aliases are ignored and cannot configure or fail DogVaradhanConfig.
    let lm_def = js_compute_regularized_dog_varadhan_landmarks(&g40, &JsValue::UNDEFINED).unwrap();
    let dog_alias_opts = make_opts(&[
        ("dogDegree", JsValue::from_f64(12.0)),
        ("dogNumLandmarks", JsValue::from_f64(4.0)),
        ("dogDegreeNormalize", JsValue::from_bool(false)),
        ("dogPExp", JsValue::from_f64(2.0)),
        ("dogEpsPsd", JsValue::from_f64(-1.0)),
        ("dogEpsSim", JsValue::from_f64(-1.0)),
        ("dogTCoarse", JsValue::from_f64(-1.0)),
        ("dogT1", JsValue::from_f64(0.5)),
        ("dogT2", JsValue::from_f64(5.0)),
        ("dogAlpha", JsValue::from_f64(0.25)),
        ("dogBetaFloor", JsValue::from_f64(-1.0)),
    ]);
    let lm_alias = js_compute_regularized_dog_varadhan_landmarks(&g40, &dog_alias_opts).unwrap();
    assert_eq!(lm_alias.num_landmarks(), lm_def.num_landmarks());
    assert_eq!(lm_alias.degree(), lm_def.degree());
    assert_eq!(lm_alias.t1(), lm_def.t1());
    assert_eq!(lm_alias.t2(), lm_def.t2());
    assert_eq!(lm_alias.alpha(), lm_def.alpha());
    assert_eq!(lm_alias.table(), lm_def.table());

    assert!(
        js_compute_regularized_dog_varadhan_landmarks(
            &g40,
            &make_opts(&[("epsSim", JsValue::from_f64(-1.0))]),
        )
        .is_err()
    );
}
