use crate::util;

use egraph_wasm::csr_graph::JsGraph;
use egraph_wasm::enums::{EntropyKernel, SolverStatus, TargetKind, TsNetBackend};
use egraph_wasm::layout_buffers::JsLayout2d;
use egraph_wasm::layout3d::JsLayout3d;
use egraph_wasm::linalg_spectral::js_per_axis_robust_normalize_layout_2d;
use egraph_wasm::tsnet::JsTsNetSolver;
use egraph_wasm::tsnet_stages::JsTsNetStage;
use util::fixtures::{enum_js, make_circle_layout, make_grid, make_opts};
use wasm_bindgen::JsValue;
use wasm_bindgen_test::*;

fn assert_err_code(err: &JsValue, expected: &str) {
    let code = js_sys::Reflect::get(err, &JsValue::from_str("code"))
        .ok()
        .and_then(|v| v.as_string());
    assert_eq!(code.as_deref(), Some(expected), "unexpected error: {err:?}");
}

#[wasm_bindgen_test]
fn tsnet_fast_coarse_ir_entropy_cache_gains_and_per_axis_norm() {
    let mut hub_edges = Vec::new();
    for v in 1..=90u32 {
        hub_edges.push(0);
        hub_edges.push(v);
        hub_edges.push(v);
        hub_edges.push(if v == 90 { 1 } else { v + 1 });
    }
    let hub91 = JsGraph::from_edge_list(91.0, &hub_edges, None, &JsValue::UNDEFINED, None).unwrap();

    // 1. rnTsnetFast + factorized IR accessors + stageTwoHopCaps validation
    let si = js_sys::Array::of3(&2.0.into(), &2.0.into(), &2.0.into());
    let caps = js_sys::Array::of3(&4.0.into(), &4.0.into(), &32.0.into());
    let mut fast = JsTsNetSolver::rn_tsnet_fast(
        &hub91,
        &make_opts(&[
            ("backend", enum_js(TsNetBackend::Exact as u32)),
            ("stageIterations", si.clone().into()),
            ("stageTwoHopCaps", caps.into()),
            ("seed", JsValue::from_f64(42.0)),
        ]),
    )
    .unwrap();
    assert_eq!(fast.total_iterations(), Some(6));
    assert!(fast.probabilities_csr().unwrap().is_none());
    let p_coarse = fast.to_stage_sparse_probabilities(0.0).unwrap();
    let p_fine = fast.to_stage_sparse_probabilities(2.0).unwrap();
    let p_full = fast.to_sparse_probabilities().unwrap();
    assert_eq!(p_fine.indices(), p_full.indices());
    assert!(p_coarse.nnz() < p_fine.nnz());
    assert_eq!(fast.num_edges(), 2 * fast.num_undirected_edges());
    assert_err_code(
        &fast.to_stage_sparse_probabilities(3.0).unwrap_err(),
        "IndexOutOfBounds",
    );

    let mut l_fast = make_circle_layout(91, 0.5);
    assert_eq!(fast.run_2d(&mut l_fast).unwrap(), SolverStatus::Completed);
    assert!(l_fast.is_all_finite());

    for bad_caps in [
        js_sys::Array::of2(&4.0.into(), &32.0.into()),
        js_sys::Array::of3(&32.0.into(), &16.0.into(), &32.0.into()),
        js_sys::Array::of3(&JsValue::NULL, &16.0.into(), &32.0.into()),
        js_sys::Array::of3(&4.0.into(), &16.0.into(), &32.0.into()),
    ] {
        let err = JsTsNetSolver::rn_tsnet_fast(
            &hub91,
            &make_opts(&[
                ("stageIterations", si.clone().into()),
                ("stageTwoHopCaps", bad_caps.into()),
            ]),
        )
        .unwrap_err();
        assert_err_code(&err, "InvalidInput");
    }

    // 2. CSR solvers return Some(SparseProbabilities) from probabilitiesCsr()
    let grid = make_grid(4, 4);
    let pure = JsTsNetSolver::pure_2hop(
        &grid,
        &make_opts(&[
            ("backend", enum_js(TsNetBackend::Exact as u32)),
            ("stageIterations", si.clone().into()),
        ]),
    )
    .unwrap();
    let csr_probs = pure.probabilities_csr().unwrap().expect("CSR probs");
    assert_eq!(csr_probs.nnz(), pure.num_edges());
    assert_eq!(pure.num_edges(), 2 * pure.num_undirected_edges());

    // 3. TsNetStage momentum + useCoarse2hop, adaptiveGains, EntropyKernel, kernelCacheTolerance
    let stage = JsTsNetStage::new(
        &JsValue::from_f64(3.0),
        &make_opts(&[
            ("lambdaR", JsValue::from_f64(0.6)),
            ("momentum", JsValue::from_f64(0.5)),
            ("useCoarse2hop", JsValue::from_bool(true)),
        ]),
    )
    .unwrap();
    assert_eq!(stage.momentum(), Some(0.5));
    assert!(stage.use_coarse_2hop());
    assert_err_code(
        &JsTsNetStage::new(
            &JsValue::from_f64(3.0),
            &make_opts(&[("momentum", JsValue::from_f64(1.0))]),
        )
        .unwrap_err(),
        "InvalidInput",
    );

    let init16 = make_circle_layout(16, 0.5);
    for ek in [
        EntropyKernel::InverseDistanceLinear,
        EntropyKernel::InverseSquaredSoftened,
    ] {
        for bk in [
            TsNetBackend::Exact,
            TsNetBackend::BarnesHut,
            TsNetBackend::FitFft,
        ] {
            let mut s = JsTsNetSolver::pure_2hop(
                &grid,
                &make_opts(&[
                    ("backend", enum_js(bk as u32)),
                    ("stageIterations", si.clone().into()),
                    ("lambdaRStage3", JsValue::from_f64(0.6)),
                    ("adaptiveGains", JsValue::from_bool(true)),
                    ("entropyKernel", enum_js(ek as u32)),
                ]),
            )
            .unwrap();
            let mut l = init16.clone();
            assert_eq!(s.run_2d(&mut l).unwrap(), SolverStatus::Completed);
            assert!(l.is_all_finite());
        }
        let mut s3 = JsTsNetSolver::pure_2hop(
            &grid,
            &make_opts(&[
                ("target", enum_js(TargetKind::Layout3d as u32)),
                ("backend", enum_js(TsNetBackend::BarnesHut as u32)),
                ("stageIterations", si.clone().into()),
                ("lambdaRStage3", JsValue::from_f64(0.6)),
                ("entropyKernel", enum_js(ek as u32)),
            ]),
        )
        .unwrap();
        let mut l3 = JsLayout3d::init(16.0, &JsValue::UNDEFINED).unwrap();
        assert_eq!(s3.run_3d(&mut l3).unwrap(), SolverStatus::Completed);
        assert!(l3.is_all_finite());
    }

    let mut s_cached = JsTsNetSolver::rn_tsnet(
        &grid,
        &make_opts(&[
            ("backend", enum_js(TsNetBackend::FitFft as u32)),
            ("stageIterations", si.clone().into()),
            ("lambdaRStage3", JsValue::from_f64(0.6)),
            ("learningRate", JsValue::from_f64(0.01)),
            ("kernelCacheTolerance", JsValue::from_f64(0.005)),
        ]),
    )
    .unwrap();
    let mut s_uncached = JsTsNetSolver::rn_tsnet(
        &grid,
        &make_opts(&[
            ("backend", enum_js(TsNetBackend::FitFft as u32)),
            ("stageIterations", si.into()),
            ("lambdaRStage3", JsValue::from_f64(0.6)),
            ("learningRate", JsValue::from_f64(0.01)),
            ("kernelCacheTolerance", JsValue::from_f64(0.0)),
        ]),
    )
    .unwrap();
    let init16_raw = init16.inner().as_slice().to_vec();
    let mut lc = init16.clone();
    let mut lu = init16;
    s_cached.run_2d(&mut lc).unwrap();
    s_uncached.run_2d(&mut lu).unwrap();
    assert!(s_cached.last_fft_stats().unwrap().kernel_cache_hits() > 0.0);
    assert_eq!(
        s_uncached.last_fft_stats().unwrap().kernel_cache_hits(),
        0.0
    );
    assert!(s_cached.total_fft_2d_calls() < s_uncached.total_fft_2d_calls());

    // 4. Top-level momentum override when stages are omitted clears preset per-stage momentum
    let si_l: js_sys::Array = [JsValue::from_f64(6.0), JsValue::from_f64(6.0)]
        .into_iter()
        .collect();
    let mut s_l_def = JsTsNetSolver::l_tsnet(
        &grid,
        &make_opts(&[
            ("k", JsValue::from_f64(15.0)),
            ("uniformPerplexity", JsValue::from_f64(7.5)),
            ("backend", enum_js(TsNetBackend::Exact as u32)),
            ("stageIterations", si_l.clone().into()),
            ("seed", JsValue::from_f64(42.0)),
        ]),
    )
    .unwrap();
    let mut s_l_mom = JsTsNetSolver::l_tsnet(
        &grid,
        &make_opts(&[
            ("k", JsValue::from_f64(15.0)),
            ("uniformPerplexity", JsValue::from_f64(7.5)),
            ("backend", enum_js(TsNetBackend::Exact as u32)),
            ("stageIterations", si_l.into()),
            ("momentum", JsValue::from_f64(0.1)),
            ("seed", JsValue::from_f64(42.0)),
        ]),
    )
    .unwrap();
    let explicit_l_stages: js_sys::Array = [
        JsValue::from(make_opts(&[
            ("iterations", JsValue::from_f64(6.0)),
            ("exaggeration", JsValue::from_f64(12.0)),
            ("lambdaKl", JsValue::from_f64(1.0)),
            ("lambdaC", JsValue::from_f64(0.1)),
            ("lambdaR", JsValue::from_f64(0.0)),
            ("momentum", JsValue::from_f64(0.1)),
        ])),
        JsValue::from(make_opts(&[
            ("iterations", JsValue::from_f64(6.0)),
            ("exaggeration", JsValue::from_f64(1.0)),
            ("lambdaKl", JsValue::from_f64(1.0)),
            ("lambdaC", JsValue::from_f64(0.01)),
            ("lambdaR", JsValue::from_f64(0.6)),
            ("momentum", JsValue::from_f64(0.1)),
        ])),
    ]
    .into_iter()
    .collect();
    let mut s_l_exp = JsTsNetSolver::l_tsnet(
        &grid,
        &make_opts(&[
            ("k", JsValue::from_f64(15.0)),
            ("uniformPerplexity", JsValue::from_f64(7.5)),
            ("backend", enum_js(TsNetBackend::Exact as u32)),
            ("stages", explicit_l_stages.into()),
            ("seed", JsValue::from_f64(42.0)),
        ]),
    )
    .unwrap();
    let mut l_def = JsLayout2d::from_coords(&init16_raw).unwrap();
    let mut l_mom = JsLayout2d::from_coords(&init16_raw).unwrap();
    let mut l_exp = JsLayout2d::from_coords(&init16_raw).unwrap();
    s_l_def.run_2d(&mut l_def).unwrap();
    s_l_mom.run_2d(&mut l_mom).unwrap();
    s_l_exp.run_2d(&mut l_exp).unwrap();
    assert_ne!(l_def.inner().as_slice(), l_mom.inner().as_slice());
    assert_eq!(l_mom.inner().as_slice(), l_exp.inner().as_slice());

    // 5. perAxisRobustNormalizeLayout2d
    let aniso_coords = [
        -1000.0f32, -1.0, -500.0, -0.5, 0.0, 0.0, 500.0, 0.5, 1000.0, 1.0, 1e6, 1e4,
    ];
    let mut aniso = JsLayout2d::from_coords(&aniso_coords).unwrap();
    js_per_axis_robust_normalize_layout_2d(
        &mut aniso,
        &make_opts(&[
            ("targetStd", JsValue::from_f64(1.0)),
            ("quantile", JsValue::from_f64(0.75)),
            ("seed", JsValue::from_f64(42.0)),
        ]),
    )
    .unwrap();
    assert!(aniso.is_all_finite());
    let xs = aniso.inner().as_slice();
    assert!(xs[0].abs() < 20.0 && xs[1].abs() < 20.0);
    assert_err_code(
        &js_per_axis_robust_normalize_layout_2d(
            &mut aniso,
            &make_opts(&[("targetStd", JsValue::from_f64(0.0))]),
        )
        .unwrap_err(),
        "InvalidInput",
    );
}
