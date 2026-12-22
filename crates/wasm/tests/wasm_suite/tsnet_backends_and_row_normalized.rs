use crate::util;

use egraph_wasm::csr_graph::JsGraph;
use egraph_wasm::enums::{MetricTarget, SolverStatus, TsNetBackend, TwoHopSamplingMode};
use egraph_wasm::layout_buffers::JsLayout2d;
use egraph_wasm::metrics_eval_dispatch::js_evaluate_metrics_2d;
use egraph_wasm::neighborhood_knn::{
    js_build_pure_2hop_knn, js_compute_knn_probabilities, js_compute_nodewise_2hop_perplexities,
    js_extract_sparse_1hop_2hop_pairs, js_extract_sparse_1hop_2hop_pairs_with_mode,
    js_graph_12hop_row_normalized_probabilities,
    js_graph_12hop_row_normalized_probabilities_with_options,
    js_graph_row_normalized_probabilities,
};
use egraph_wasm::tsnet::JsTsNetSolver;
use util::fixtures::{
    assert_layouts_bit_exact, enum_js, make_circle_layout, make_grid, make_opts, targets_js,
    u32_typed_js,
};
use wasm_bindgen::JsValue;
use wasm_bindgen_test::*;

#[wasm_bindgen_test]
fn tsnet_pure_2hop_and_row_normalized_backends() {
    let grid = make_grid(4, 4);
    let init = make_circle_layout(16, 0.5);
    let stages_4 = js_sys::Array::of3(
        &JsValue::from_f64(4.0),
        &JsValue::from_f64(4.0),
        &JsValue::from_f64(4.0),
    );
    let stages_2 = js_sys::Array::of3(
        &JsValue::from_f64(2.0),
        &JsValue::from_f64(2.0),
        &JsValue::from_f64(2.0),
    );

    for backend in [
        TsNetBackend::Exact,
        TsNetBackend::BarnesHut,
        TsNetBackend::FitFft,
        TsNetBackend::LinearFft,
    ] {
        let opts = make_opts(&[
            ("backend", enum_js(backend as u32)),
            ("stageIterations", stages_4.clone().into()),
            ("lambdaRStage3", JsValue::from_f64(0.5)),
            ("learningRate", JsValue::from_f64(25.0)),
            ("seed", JsValue::from_f64(42.0)),
        ]);

        let mut s_run = JsTsNetSolver::pure_2hop(&grid, &opts).expect("tsnet pure2Hop");
        let mut s_step = JsTsNetSolver::pure_2hop(&grid, &opts).expect("tsnet pure2Hop step");

        let mut l_run = init.clone();
        let mut l_step = init.clone();
        let ptr_before = l_step.coords_ptr();

        assert_eq!(s_run.status(), SolverStatus::Initialized);
        assert!(s_run.sampling_mode().is_none());
        assert_eq!(s_run.total_iterations(), Some(12));
        assert_eq!(s_run.run_2d(&mut l_run).unwrap(), SolverStatus::Completed);
        assert!(s_run.is_finished());

        assert_eq!(
            s_step.run_steps_2d(&mut l_step, 5.0).unwrap(),
            SolverStatus::Running
        );
        assert_eq!(s_step.iteration(), 5);
        assert_eq!(s_step.stage_index(), 1);
        while !s_step.is_finished() {
            s_step.step_2d(&mut l_step).unwrap();
        }
        assert_eq!(l_step.coords_ptr(), ptr_before);
        assert_eq!(s_step.status(), SolverStatus::Completed);
        assert_eq!(s_step.total_fft_2d_calls(), s_run.total_fft_2d_calls());
        assert_layouts_bit_exact(&l_run, &l_step);
        if matches!(backend, TsNetBackend::FitFft | TsNetBackend::LinearFft) {
            assert!(s_run.total_fft_2d_calls() > 0.0);
        } else {
            assert_eq!(s_run.total_fft_2d_calls(), 0.0);
        }
    }

    // fromKnn and fromProbabilities
    let pure = js_build_pure_2hop_knn(&grid).unwrap();
    let knn = pure.knn();
    let perps = js_compute_nodewise_2hop_perplexities(&grid, &JsValue::UNDEFINED).unwrap();
    let probs = js_compute_knn_probabilities(&knn, &perps, &JsValue::UNDEFINED).unwrap();

    let s_knn = JsTsNetSolver::from_knn(
        &knn,
        &make_opts(&[
            ("perplexities", perps.into()),
            ("backend", enum_js(TsNetBackend::FitFft as u32)),
            ("stageIterations", stages_2.clone().into()),
            ("learningRate", JsValue::from_f64(20.0)),
            ("seed", JsValue::from_f64(42.0)),
        ]),
    )
    .unwrap();
    let s_probs = JsTsNetSolver::from_probabilities(
        &probs,
        &make_opts(&[
            ("backend", enum_js(TsNetBackend::FitFft as u32)),
            ("stageIterations", stages_2.clone().into()),
            ("learningRate", JsValue::from_f64(20.0)),
            ("seed", JsValue::from_f64(42.0)),
        ]),
    )
    .unwrap();
    assert_eq!(s_knn.num_nodes(), 16);
    assert_eq!(s_probs.total_iterations(), Some(6));

    // Explicit learningRate default (200.0, no hidden auto-scaling/cap) + fromGraphRowNormalized
    let rn_opts = make_opts(&[
        ("w2", JsValue::from_f64(0.5)),
        ("max2hopPerNode", JsValue::from_f64(8.0)),
        ("degreeBeta", JsValue::from_f64(0.35)),
        ("backend", enum_js(TsNetBackend::FitFft as u32)),
        ("stageIterations", stages_2.clone().into()),
        ("seed", JsValue::from_f64(42.0)),
    ]);
    let mut rn_run =
        JsTsNetSolver::from_graph_row_normalized(&grid, &rn_opts).expect("fromGraphRowNormalized");
    assert_eq!(
        rn_run.sampling_mode(),
        Some(TwoHopSamplingMode::TwoStepRandomWalk)
    );
    let mut rn_step = JsTsNetSolver::from_graph_row_normalized(&grid, &rn_opts)
        .expect("fromGraphRowNormalized step");
    assert_eq!(
        rn_step.sampling_mode(),
        Some(TwoHopSamplingMode::TwoStepRandomWalk)
    );
    let mut lrn_run = init.clone();
    let mut lrn_step = init.clone();
    assert_eq!(
        rn_run.run_2d(&mut lrn_run).unwrap(),
        SolverStatus::Completed
    );
    while !rn_step.is_finished() {
        rn_step.step_2d(&mut lrn_step).unwrap();
    }
    assert_layouts_bit_exact(&lrn_run, &lrn_step);
    assert!((rn_run.current_stage_lr() - 200.0).abs() < 1e-12);

    // Explicit learningRate override is respected verbatim
    let rn_explicit_lr = JsTsNetSolver::from_graph_row_normalized(
        &grid,
        &make_opts(&[
            ("w2", JsValue::from_f64(0.5)),
            ("learningRate", JsValue::from_f64(32.0)),
            ("backend", enum_js(TsNetBackend::FitFft as u32)),
            ("stageIterations", stages_2.clone().into()),
            ("seed", JsValue::from_f64(42.0)),
        ]),
    )
    .expect("fromGraphRowNormalized explicit lr");
    assert!((rn_explicit_lr.current_stage_lr() - 32.0).abs() < 1e-12);

    // Explicit mode override in fromGraphRowNormalized
    let rn_deg_opts = make_opts(&[
        ("w2", JsValue::from_f64(0.5)),
        (
            "mode",
            enum_js(TwoHopSamplingMode::DegreeOrderedHubSuppressed as u32),
        ),
        ("maxBridgeDegree", JsValue::from_f64(4.0)),
        ("backend", enum_js(TsNetBackend::Exact as u32)),
        ("stageIterations", stages_2.clone().into()),
    ]);
    let rn_deg = JsTsNetSolver::from_graph_row_normalized(&grid, &rn_deg_opts).unwrap();
    assert_eq!(
        rn_deg.sampling_mode(),
        Some(TwoHopSamplingMode::DegreeOrderedHubSuppressed)
    );

    // w2 = 0.0 parity with graphRowNormalizedProbabilities + fromProbabilities
    let probs_1hop = js_graph_row_normalized_probabilities(&grid).unwrap();
    let mut s_rn0 = JsTsNetSolver::from_graph_row_normalized(
        &grid,
        &make_opts(&[
            ("w2", JsValue::from_f64(0.0)),
            ("backend", enum_js(TsNetBackend::FitFft as u32)),
            ("stageIterations", stages_2.clone().into()),
            ("seed", JsValue::from_f64(42.0)),
        ]),
    )
    .unwrap();
    let mut s_p0 = JsTsNetSolver::from_probabilities(
        &probs_1hop,
        &make_opts(&[
            ("backend", enum_js(TsNetBackend::FitFft as u32)),
            ("stageIterations", stages_2.into()),
            ("seed", JsValue::from_f64(42.0)),
        ]),
    )
    .unwrap();
    let mut lp0 = init.clone();
    let mut lr0 = init;
    s_rn0.run_2d(&mut lr0).unwrap();
    s_p0.run_2d(&mut lp0).unwrap();
    assert_layouts_bit_exact(&lr0, &lp0);
    assert!(JsTsNetSolver::from_graph_row_normalized(&grid, &JsValue::from_f64(-0.1)).is_err());
}

#[wasm_bindgen_test]
fn tsnet_presets_defaults_warmup_and_subreports() {
    // 1. Default alignment: graph12hopRowNormalizedProbabilities* and fromGraphRowNormalized*
    // default to TwoStepRandomWalk + max2hopPerNode = 256, while extractSparse1hop2hopPairs* defaults to 32.
    let mut k40_edges = Vec::new();
    for v in 1..40u32 {
        k40_edges.push(0);
        k40_edges.push(v);
        if v + 1 < 40 {
            k40_edges.push(v);
            k40_edges.push(v + 1);
        }
    }
    let hub40 = JsGraph::from_edge_list(40.0, &k40_edges, None, &JsValue::UNDEFINED, None).unwrap();
    let p_def = js_graph_12hop_row_normalized_probabilities(&hub40, &JsValue::UNDEFINED).unwrap();
    let p_with_def =
        js_graph_12hop_row_normalized_probabilities_with_options(&hub40, &JsValue::UNDEFINED)
            .unwrap();
    let p_explicit = js_graph_12hop_row_normalized_probabilities_with_options(
        &hub40,
        &make_opts(&[
            ("w2", JsValue::from_f64(0.5)),
            ("max2hopPerNode", JsValue::from_f64(256.0)),
            (
                "mode",
                enum_js(TwoHopSamplingMode::TwoStepRandomWalk as u32),
            ),
        ]),
    )
    .unwrap();
    let p_32 = js_graph_12hop_row_normalized_probabilities_with_options(
        &hub40,
        &make_opts(&[
            ("w2", JsValue::from_f64(0.5)),
            ("max2hopPerNode", JsValue::from_f64(32.0)),
            (
                "mode",
                enum_js(TwoHopSamplingMode::TwoStepRandomWalk as u32),
            ),
        ]),
    )
    .unwrap();
    assert_eq!(p_def.indices(), p_explicit.indices());
    assert_eq!(p_def.values(), p_explicit.values());
    assert_eq!(p_with_def.indices(), p_explicit.indices());
    assert_eq!(p_with_def.values(), p_explicit.values());
    assert_ne!(p_def.indices(), p_32.indices());

    let sp_def = js_extract_sparse_1hop_2hop_pairs(&hub40, None, &JsValue::UNDEFINED).unwrap();
    let sp_mode_def =
        js_extract_sparse_1hop_2hop_pairs_with_mode(&hub40, &JsValue::UNDEFINED).unwrap();
    let sp_rw = js_extract_sparse_1hop_2hop_pairs_with_mode(
        &hub40,
        &make_opts(&[(
            "mode",
            enum_js(TwoHopSamplingMode::TwoStepRandomWalk as u32),
        )]),
    )
    .unwrap();
    assert_eq!(sp_def.u2(), sp_rw.u2());
    assert_eq!(sp_mode_def.u2(), sp_rw.u2());

    let rn_with_def =
        JsTsNetSolver::from_graph_row_normalized_with_options(&hub40, &JsValue::UNDEFINED).unwrap();
    assert_eq!(
        rn_with_def.sampling_mode(),
        Some(TwoHopSamplingMode::TwoStepRandomWalk)
    );

    // 2. Presets (rnTsnet, graphTsne, lTsnet), non-clobbering, currentEffectiveLr, and n <= 1
    let mut ring110_edges = Vec::new();
    for i in 0..110u32 {
        ring110_edges.push(i);
        ring110_edges.push((i + 1) % 110);
    }
    let ring110 =
        JsGraph::from_edge_list(110.0, &ring110_edges, None, &JsValue::UNDEFINED, None).unwrap();
    let mut rn_s = JsTsNetSolver::rn_tsnet(
        &ring110,
        &make_opts(&[
            ("backend", enum_js(TsNetBackend::Exact as u32)),
            (
                "stageIterations",
                js_sys::Array::of3(&4.0.into(), &2.0.into(), &2.0.into()).into(),
            ),
        ]),
    )
    .unwrap();
    assert_eq!(
        rn_s.sampling_mode(),
        Some(TwoHopSamplingMode::TwoStepRandomWalk)
    );
    let stage_lr = rn_s.current_stage_lr();
    assert!(stage_lr > 0.0);
    assert!((rn_s.current_effective_lr() - stage_lr / 25.0).abs() < 1e-12);
    let mut l_rn = make_circle_layout(110, 1.0);
    assert_eq!(rn_s.step_2d(&mut l_rn).unwrap(), SolverStatus::Running);
    assert!((rn_s.current_effective_lr() - stage_lr * (2.0 / 25.0)).abs() < 1e-12);
    assert_eq!(rn_s.run_2d(&mut l_rn).unwrap(), SolverStatus::Completed);
    assert_eq!(rn_s.current_effective_lr(), 0.0);
    assert!(l_rn.is_all_finite());

    let rn_unc = JsTsNetSolver::rn_tsnet(
        &ring110,
        &make_opts(&[
            ("backend", enum_js(TsNetBackend::Exact as u32)),
            ("w2", JsValue::from_f64(0.35)),
            ("max2hopPerNode", JsValue::NULL),
            (
                "stageIterations",
                js_sys::Array::of3(&2.0.into(), &2.0.into(), &2.0.into()).into(),
            ),
        ]),
    )
    .unwrap();
    assert_eq!(
        rn_unc.sampling_mode(),
        Some(TwoHopSamplingMode::TwoStepRandomWalk)
    );

    let mut gt_s = JsTsNetSolver::graph_tsne(
        &hub40,
        &make_opts(&[
            ("backend", enum_js(TsNetBackend::Exact as u32)),
            (
                "stageIterations",
                js_sys::Array::of3(&2.0.into(), &2.0.into(), &2.0.into()).into(),
            ),
        ]),
    )
    .unwrap();
    assert!(gt_s.sampling_mode().is_none());
    let mut l_gt = make_circle_layout(40, 1.0);
    assert_eq!(gt_s.run_2d(&mut l_gt).unwrap(), SolverStatus::Completed);
    assert!(l_gt.is_all_finite());

    // rnTsnetBalanced (4 stages) & rnTsnetDrng (3 stages) defaults and stageIterations guards
    let bal_def = JsTsNetSolver::rn_tsnet_balanced(
        &hub40,
        &make_opts(&[("backend", enum_js(TsNetBackend::Exact as u32))]),
    )
    .unwrap();
    assert_eq!(bal_def.total_iterations(), Some(1000));
    let drng_def = JsTsNetSolver::rn_tsnet_drng(
        &hub40,
        &make_opts(&[("backend", enum_js(TsNetBackend::Exact as u32))]),
    )
    .unwrap();
    assert_eq!(drng_def.total_iterations(), Some(1000));
    assert!(
        JsTsNetSolver::rn_tsnet_balanced(
            &hub40,
            &make_opts(&[(
                "stageIterations",
                js_sys::Array::of3(&2.0.into(), &2.0.into(), &2.0.into()).into(),
            )]),
        )
        .is_err()
    );
    let mut bal_4 = JsTsNetSolver::rn_tsnet_balanced(
        &hub40,
        &make_opts(&[
            ("backend", enum_js(TsNetBackend::Exact as u32)),
            (
                "stageIterations",
                js_sys::Array::of4(&2.0.into(), &2.0.into(), &2.0.into(), &2.0.into()).into(),
            ),
        ]),
    )
    .unwrap();
    assert_eq!(bal_4.total_iterations(), Some(8));
    let mut l_bal4 = make_circle_layout(40, 1.0);
    assert_eq!(bal_4.run_2d(&mut l_bal4).unwrap(), SolverStatus::Completed);
    assert!(l_bal4.is_all_finite());

    // Explicit w2 and hop2Budget overrides clear preset stage values in WASM
    let bal_w2 = JsTsNetSolver::rn_tsnet_balanced(
        &hub40,
        &make_opts(&[
            ("backend", enum_js(TsNetBackend::Exact as u32)),
            ("w2", JsValue::from_f64(0.05)),
        ]),
    )
    .unwrap();
    let bal_sw2 = JsTsNetSolver::rn_tsnet_balanced(
        &hub40,
        &make_opts(&[
            ("backend", enum_js(TsNetBackend::Exact as u32)),
            (
                "stageW2",
                js_sys::Array::of4(&0.05.into(), &0.05.into(), &0.05.into(), &0.05.into()).into(),
            ),
        ]),
    )
    .unwrap();
    assert_eq!(
        bal_w2.to_stage_sparse_probabilities(0.0).unwrap().values(),
        bal_sw2.to_stage_sparse_probabilities(0.0).unwrap().values()
    );
    assert_ne!(
        bal_w2.to_stage_sparse_probabilities(0.0).unwrap().values(),
        bal_def.to_stage_sparse_probabilities(0.0).unwrap().values()
    );

    let unc_hb = make_opts(&[("kind", JsValue::from_str("uncapped"))]);
    let bal_hb = JsTsNetSolver::rn_tsnet_balanced(
        &hub40,
        &make_opts(&[
            ("backend", enum_js(TsNetBackend::Exact as u32)),
            ("hop2Budget", unc_hb.clone().into()),
        ]),
    )
    .unwrap();
    let bal_shb = JsTsNetSolver::rn_tsnet_balanced(
        &hub40,
        &make_opts(&[
            ("backend", enum_js(TsNetBackend::Exact as u32)),
            (
                "stageHop2Budgets",
                js_sys::Array::of4(
                    &unc_hb.clone().into(),
                    &unc_hb.clone().into(),
                    &unc_hb.clone().into(),
                    &unc_hb.clone().into(),
                )
                .into(),
            ),
        ]),
    )
    .unwrap();
    assert_eq!(
        bal_hb.to_stage_sparse_probabilities(3.0).unwrap().values(),
        bal_shb.to_stage_sparse_probabilities(3.0).unwrap().values()
    );
    assert_ne!(
        bal_hb.to_stage_sparse_probabilities(3.0).unwrap().values(),
        bal_def.to_stage_sparse_probabilities(3.0).unwrap().values()
    );

    let drng_w2 = JsTsNetSolver::rn_tsnet_drng(
        &hub40,
        &make_opts(&[
            ("backend", enum_js(TsNetBackend::Exact as u32)),
            ("w2", JsValue::from_f64(0.05)),
        ]),
    )
    .unwrap();
    assert_ne!(
        drng_w2.to_stage_sparse_probabilities(0.0).unwrap().values(),
        drng_def
            .to_stage_sparse_probabilities(0.0)
            .unwrap()
            .values()
    );
    assert!(
        JsTsNetSolver::rn_tsnet_balanced(
            &hub40,
            &make_opts(&[
                ("backend", enum_js(TsNetBackend::Exact as u32)),
                ("w2", JsValue::from_f64(0.0)),
            ]),
        )
        .is_err()
    );
    let bal_1hop = JsTsNetSolver::rn_tsnet_balanced(
        &hub40,
        &make_opts(&[
            ("backend", enum_js(TsNetBackend::Exact as u32)),
            ("w2", JsValue::from_f64(0.0)),
            ("hop2Budget", unc_hb.into()),
        ]),
    )
    .unwrap();
    assert_eq!(
        bal_1hop.to_stage_sparse_probabilities(0.0).unwrap().nnz(),
        2 * hub40.num_edges()
    );

    // Verify rnTsnet defaults to max2hopPerNode = 256 (matching 256, differing from 32 and null)
    let mut hub300_edges = Vec::new();
    for v in 1..=300u32 {
        hub300_edges.push(0);
        hub300_edges.push(v);
        hub300_edges.push(v);
        hub300_edges.push(if v == 300 { 1 } else { v + 1 });
    }
    let hub300 =
        JsGraph::from_edge_list(301.0, &hub300_edges, None, &JsValue::UNDEFINED, None).unwrap();
    let si2 = js_sys::Array::of3(&2.0.into(), &2.0.into(), &2.0.into());
    let mut s_hub_def = JsTsNetSolver::rn_tsnet(
        &hub300,
        &make_opts(&[
            ("backend", enum_js(TsNetBackend::Exact as u32)),
            ("stageIterations", si2.clone().into()),
            ("seed", JsValue::from_f64(42.0)),
        ]),
    )
    .unwrap();
    let mut s_hub_256 = JsTsNetSolver::rn_tsnet(
        &hub300,
        &make_opts(&[
            ("backend", enum_js(TsNetBackend::Exact as u32)),
            ("max2hopPerNode", JsValue::from_f64(256.0)),
            ("stageIterations", si2.clone().into()),
            ("seed", JsValue::from_f64(42.0)),
        ]),
    )
    .unwrap();
    let mut s_hub_32 = JsTsNetSolver::rn_tsnet(
        &hub300,
        &make_opts(&[
            ("backend", enum_js(TsNetBackend::Exact as u32)),
            ("max2hopPerNode", JsValue::from_f64(32.0)),
            ("stageIterations", si2.clone().into()),
            ("seed", JsValue::from_f64(42.0)),
        ]),
    )
    .unwrap();
    let mut s_hub_unc = JsTsNetSolver::rn_tsnet(
        &hub300,
        &make_opts(&[
            ("backend", enum_js(TsNetBackend::Exact as u32)),
            ("max2hopPerNode", JsValue::NULL),
            ("stageIterations", si2.into()),
            ("seed", JsValue::from_f64(42.0)),
        ]),
    )
    .unwrap();
    let hub_init = make_circle_layout(301, 1.0);
    let mut l_hdef = hub_init.clone();
    let mut l_h256 = hub_init.clone();
    let mut l_h32 = hub_init.clone();
    let mut l_hunc = hub_init;
    s_hub_def.run_2d(&mut l_hdef).unwrap();
    s_hub_256.run_2d(&mut l_h256).unwrap();
    s_hub_32.run_2d(&mut l_h32).unwrap();
    s_hub_unc.run_2d(&mut l_hunc).unwrap();
    assert_layouts_bit_exact(&l_hdef, &l_h256);
    assert_ne!(l_hdef.inner().as_slice(), l_h32.inner().as_slice());
    assert_ne!(l_hdef.inner().as_slice(), l_hunc.inner().as_slice());

    // lTsnet V1 preserves 2-stage [250, 250] (500 total) and learningRate = 200.0 when options only set backend
    let mut l_s = JsTsNetSolver::l_tsnet(
        &ring110,
        &make_opts(&[("backend", enum_js(TsNetBackend::Exact as u32))]),
    )
    .unwrap();
    assert_eq!(l_s.total_iterations(), Some(500));
    assert!((l_s.current_stage_lr() - 200.0).abs() < 1e-12);
    assert!((l_s.current_effective_lr() - 200.0).abs() < 1e-12);
    let mut l_s_buf = make_circle_layout(110, 1.0);
    l_s.run_steps_2d(&mut l_s_buf, 260.0).unwrap();
    assert_eq!(l_s.stage_index(), 1);

    // lTsnet preserves 2-stage schedule when stage-level options (exaggeration, stageIterations,
    // lambdaRStage2) are passed, and fails fast on 3-stage options.
    let mut l_exagg = JsTsNetSolver::l_tsnet(
        &hub40,
        &make_opts(&[
            ("backend", enum_js(TsNetBackend::Exact as u32)),
            ("exaggeration", JsValue::from_f64(2.0)),
            (
                "stageIterations",
                js_sys::Array::of2(&4.0.into(), &4.0.into()).into(),
            ),
            ("lambdaRStage2", JsValue::from_f64(0.4)),
        ]),
    )
    .unwrap();
    assert_eq!(l_exagg.total_iterations(), Some(8));
    let mut l_exagg_layout = make_circle_layout(40, 1.0);
    assert_eq!(
        l_exagg.run_2d(&mut l_exagg_layout).unwrap(),
        SolverStatus::Completed
    );
    assert_eq!(l_exagg.stage_index(), 1);
    assert!(l_exagg_layout.is_all_finite());

    let l_exagg_only = JsTsNetSolver::l_tsnet(
        &hub40,
        &make_opts(&[
            ("backend", enum_js(TsNetBackend::Exact as u32)),
            ("exaggeration", JsValue::from_f64(2.0)),
        ]),
    )
    .unwrap();
    assert_eq!(l_exagg_only.total_iterations(), Some(500));

    for bad_l_opts in [
        make_opts(&[(
            "stageIterations",
            js_sys::Array::of3(&4.0.into(), &4.0.into(), &4.0.into()).into(),
        )]),
        make_opts(&[("lambdaCStage3", JsValue::from_f64(0.0))]),
        make_opts(&[("lambdaRStage3", JsValue::from_f64(0.0))]),
    ] {
        let err = JsTsNetSolver::l_tsnet(&hub40, &bad_l_opts)
            .expect_err("2-stage lTsnet must reject 3-stage overrides");
        assert_eq!(
            js_sys::Reflect::get(&err, &"code".into())
                .unwrap()
                .as_string(),
            Some("InvalidInput".to_owned())
        );
    }

    // lTsnet edge cases n == 0 and n == 1
    let g0 = JsGraph::from_edge_list(0.0, &[], None, &JsValue::UNDEFINED, None).unwrap();
    let mut l0 = JsLayout2d::zeros(0.0).unwrap();
    let mut s0 = JsTsNetSolver::l_tsnet(&g0, &JsValue::UNDEFINED).unwrap();
    let st0 = s0.run_2d(&mut l0).unwrap();
    assert!(matches!(
        st0,
        SolverStatus::Converged | SolverStatus::Completed
    ));
    assert!(s0.is_finished());
    let g1 = JsGraph::from_edge_list(1.0, &[], None, &JsValue::UNDEFINED, None).unwrap();
    let mut l1 = JsLayout2d::zeros(1.0).unwrap();
    let mut s1 = JsTsNetSolver::l_tsnet(&g1, &JsValue::UNDEFINED).unwrap();
    let st1 = s1.run_2d(&mut l1).unwrap();
    assert!(matches!(
        st1,
        SolverStatus::Converged | SolverStatus::Completed
    ));
    assert!(s1.is_finished());

    // 3. MetricReport sub-reports (layoutDegeneracyDetail & clusterAreaReport)
    let grid = make_grid(4, 4);
    let mut coords = Vec::with_capacity(32);
    let mut labels = Vec::with_capacity(16);
    for r in 0..4 {
        for c in 0..4 {
            coords.push(c as f32);
            coords.push(r as f32);
            labels.push(if r < 2 { 0 } else { 1 });
        }
    }
    let grid_layout = JsLayout2d::from_coords(&coords).unwrap();
    let rep = js_evaluate_metrics_2d(
        &grid,
        &grid_layout,
        &targets_js(&[
            MetricTarget::LayoutDegeneracy,
            MetricTarget::ClusterAreaFaithfulness,
        ]),
        &make_opts(&[("labels", u32_typed_js(&labels))]),
    )
    .unwrap();
    let deg = rep
        .layout_degeneracy_detail()
        .expect("layoutDegeneracyDetail");
    assert_eq!(deg.num_nodes(), 16);
    assert_eq!(deg.zero_length_edges(), 0);
    let car = rep.cluster_area_report().expect("clusterAreaReport");
    assert!((car.caf() - rep.cluster_area_faithfulness().unwrap()).abs() < 1e-12);
    assert_eq!(car.num_clusters(), 2);
    assert_eq!(car.num_nodes(), 16);
    assert!(car.cluster_ids().is_none());
    assert!(car.counts().is_none());
    assert!(car.p().is_none());
    assert!(car.q().is_none());
    assert!(car.purity().is_none());
    assert!(car.resolution().is_none());
    assert!(car.res_density_per_cluster().is_none());
    assert!(car.res_deconv_per_cluster().is_none());
    assert!(car.caf_per_cluster().is_none());
    assert!(car.coherence().is_none());

    // 4. KernelCompensationPolicy (including HockneyEastwoodOptimalNonneg)
    let kc_opt = egraph_wasm::pluggable_fft_policies::JsKernelCompensationPolicy::hockney_eastwood_optimal_nonneg(Some(0.75))
        .expect("optimal nonneg");
    assert_eq!(kc_opt.kind(), "hockneyEastwoodOptimalNonneg");
    assert_eq!(kc_opt.blend(), Some(0.75));
    assert!(
        egraph_wasm::pluggable_fft_policies::JsKernelCompensationPolicy::hockney_eastwood_optimal_nonneg(Some(1.2))
            .is_err()
    );
    let kc_js = make_opts(&[
        ("kind", JsValue::from_str("hockneyEastwoodOptimalNonneg")),
        ("blend", JsValue::from_f64(0.75)),
    ]);
    let mut s_kc = JsTsNetSolver::rn_tsnet(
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
            ("kernelCompensation", kc_js.into()),
            ("seed", JsValue::from_f64(42.0)),
        ]),
    )
    .expect("rn_tsnet with hockneyEastwoodOptimalNonneg");
    assert_eq!(
        s_kc.kernel_compensation().map(|k| k.kind()),
        Some("hockneyEastwoodOptimalNonneg".to_owned())
    );
    let mut l_kc = make_circle_layout(16, 0.5);
    assert_eq!(s_kc.run_2d(&mut l_kc).unwrap(), SolverStatus::Completed);
    assert!(l_kc.is_all_finite());
}
