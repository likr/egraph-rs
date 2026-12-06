//! Tests verifying Wave 2-5 option defaults, getters/setters, and fail-fast validation.

use crate::util;

use egraph_wasm::backbone::JsBackboneSolver;
use egraph_wasm::cluster_layout::{JsClusterRefineSolver, JsGroupInABoxSolver};
use egraph_wasm::constraints_layering::{
    JsSeparationConstraint, js_project_1d, js_project_layout_axis,
};
use egraph_wasm::constraints_twin_declutter::{JsTwinDeclutterer, js_declutter_twins_2d};
use egraph_wasm::enums::{LayoutAxis, ManifoldKind};
use egraph_wasm::force_baselines::{JsGemSolver, JsSelLayoutSolver};
use egraph_wasm::force_classic::JsLinLogSolver;
use egraph_wasm::force_fr::JsFruchtermanReingoldSolver;
use egraph_wasm::force_multilevel::{JsForceAtlas2Solver, JsYifanHuSolver};
use egraph_wasm::gumap::JsGuMapSolver;
use egraph_wasm::ib_umap::JsIbUmapSolver;
use egraph_wasm::layout_buffers::JsLayout2d;
use egraph_wasm::linalg_amg::JsAmgPcgSolver;
use egraph_wasm::linalg_chebyshev_kernel::JsChebyshevDogKernel;
use egraph_wasm::linalg_resistance::{
    js_compute_effective_resistances, js_resistance_curvature_flow,
};
use egraph_wasm::linalg_spectral::{js_koren_spectral_init, js_smallest_laplacian_eigenpairs};
use egraph_wasm::manifold::JsManifoldLayout2d;
use egraph_wasm::mds_generators::JsPivotMds;
use egraph_wasm::metrics_cluster_rta::js_cluster_area_faithfulness;
use egraph_wasm::neighborhood_knn::{
    js_build_capped_12hop_knn, js_compute_fuzzy_simplicial_set, js_compute_knn_probabilities,
    js_find_ab_params,
};
use egraph_wasm::overlap_pfs_sfc::JsSfcLayout;
use egraph_wasm::overlap_prism::JsPrismOverlapRemoval;
use egraph_wasm::overlap_tree_forbid::{JsForbidOverlapRemoval, JsGTreeOverlapRemoval};
use egraph_wasm::sgd_snap::JsSnapTFdpSolver;
use egraph_wasm::sgd2::JsSgd2Solver;
use egraph_wasm::spatial_refiner::JsSpatialIntruderRefiner;
use egraph_wasm::spatial_trees::{JsArenaOctree3d, JsDynamicKdTree};
use egraph_wasm::stress_kamada::JsStressMajorizationSolver;
use egraph_wasm::stress_kamada_kawai::JsKamadaKawaiSolver;
use egraph_wasm::stress_multilevel_baselines::{JsGripSolver, JsMaxentStressSolver};
use egraph_wasm::tsnet::JsTsNetSolver;
use util::fixtures::{assert_layouts_bit_exact, enum_js, make_grid, make_opts, u32_typed_js};
use wasm_bindgen::JsValue;
use wasm_bindgen_test::*;

#[wasm_bindgen_test]
fn ib_umap_default_max_2hop_is_32_and_validates() {
    let graph = make_grid(4, 4);
    let mut s_def = JsIbUmapSolver::new(&graph, &JsValue::UNDEFINED).unwrap();
    let opts_32 = make_opts(&[("max2hopPerNode", JsValue::from_f64(32.0))]);
    let mut s_32 = JsIbUmapSolver::new(&graph, &opts_32).unwrap();

    let mut l_def = JsLayout2d::init(16.0, &JsValue::from_f64(42.0), None).unwrap();
    let mut l_32 = JsLayout2d::init(16.0, &JsValue::from_f64(42.0), None).unwrap();
    s_def.run(&mut l_def).unwrap();
    s_32.run(&mut l_32).unwrap();
    assert_layouts_bit_exact(&l_def, &l_32);

    let knn = js_build_capped_12hop_knn(&graph, Some(4.0), &JsValue::UNDEFINED)
        .unwrap()
        .knn();
    let fuzzy = js_compute_fuzzy_simplicial_set(&knn, &JsValue::UNDEFINED, None, None).unwrap();
    assert!(JsIbUmapSolver::from_knn(&knn, &opts_32).is_ok());
    assert!(JsIbUmapSolver::from_fuzzy_set(&fuzzy, &JsValue::UNDEFINED, &opts_32).is_ok());

    let bad_tier2 = make_opts(&[("tier2Margin", JsValue::from_f64(0.0))]);
    assert!(JsIbUmapSolver::new(&graph, &bad_tier2).is_err());
    let bad_z = make_opts(&[
        ("backend", JsValue::from_str("exact")),
        ("minTotalZ", JsValue::from_f64(0.0)),
    ]);
    assert!(JsIbUmapSolver::new(&graph, &bad_z).is_err());
}

#[wasm_bindgen_test]
fn manifold_poincare_eps_accessors_and_validation() {
    let mut m = JsManifoldLayout2d::init(
        &enum_js(ManifoldKind::HyperbolicPoincare as u32),
        6.0,
        &JsValue::UNDEFINED,
    )
    .unwrap();
    assert!(m.poincare_eps() > 0.0 && m.poincare_eps() < 1e-3);
    m.set_poincare_eps(1e-4).unwrap();
    assert!((m.poincare_eps() - 1e-4).abs() < 1e-7);

    let rec = m.metric().unwrap();
    let eps_val = js_sys::Reflect::get(&rec, &JsValue::from_str("poincareEps"))
        .unwrap()
        .as_f64()
        .unwrap();
    assert!((eps_val - 1e-4).abs() < 1e-7);

    m.normalize_std(Some(0.25)).unwrap();
    assert!((m.poincare_eps() - 1e-4).abs() < 1e-7);

    assert!(m.set_poincare_eps(0.0).is_err());
    assert!(m.set_poincare_eps(1.0).is_err());
    assert!(m.set_poincare_eps(f64::NAN).is_err());
    assert_eq!(m.kind(), ManifoldKind::HyperbolicPoincare);
}

#[wasm_bindgen_test]
fn spatial_trees_options_getters_setters_and_validation() {
    let oct_opts = make_opts(&[
        ("maxDepth", JsValue::from_f64(24.0)),
        ("coincidentDistSq", JsValue::from_f64(1e-10)),
        ("entropyMinDist", JsValue::from_f64(1e-5)),
        ("traversalStackCap", JsValue::from_f64(128.0)),
    ]);
    let mut oct = JsArenaOctree3d::new(&oct_opts).unwrap();
    assert_eq!(oct.max_depth(), 24);
    assert!((oct.coincident_dist_sq() - 1e-10).abs() < 1e-18);
    assert!((oct.entropy_min_dist() - 1e-5).abs() < 1e-12);
    assert_eq!(oct.traversal_stack_cap(), 128);

    oct.set_max_depth(16.0).unwrap();
    oct.set_coincident_dist_sq(1e-9).unwrap();
    oct.set_entropy_min_dist(1e-4).unwrap();
    oct.set_traversal_stack_cap(64.0).unwrap();
    assert_eq!(oct.max_depth(), 16);
    assert_eq!(oct.traversal_stack_cap(), 64);

    assert!(oct.set_max_depth(0.0).is_err());
    assert!(oct.set_coincident_dist_sq(-1.0).is_err());
    assert!(oct.set_entropy_min_dist(-1.0).is_err());
    assert!(oct.set_traversal_stack_cap(0.0).is_err());
    assert!(JsArenaOctree3d::new(&make_opts(&[("maxDepth", JsValue::from_f64(0.0))])).is_err());

    let kd_opts = make_opts(&[("leafSize", JsValue::from_f64(4.0))]);
    let mut kd = JsDynamicKdTree::new(
        &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        4.0,
        2.0,
        &kd_opts,
    )
    .unwrap();
    assert_eq!(kd.leaf_size(), 4);
    kd.set_leaf_size(2.0).unwrap();
    assert_eq!(kd.leaf_size(), 2);
    assert!(kd.set_leaf_size(0.0).is_err());
    assert!(
        JsDynamicKdTree::from_flat(
            &[0.0, 0.0, 1.0, 1.0],
            2.0,
            2.0,
            &make_opts(&[("leafSize", JsValue::from_f64(0.0))])
        )
        .is_err()
    );
}

#[wasm_bindgen_test]
fn spectral_defaults_and_options_match_core() {
    let graph = make_grid(4, 4);
    let l_def = js_koren_spectral_init(&graph, &JsValue::UNDEFINED).unwrap();
    let opts_core = make_opts(&[
        ("tol", JsValue::from_f64(1e-6)),
        ("maxIterations", JsValue::from_f64(300.0)),
    ]);
    let l_core = js_koren_spectral_init(&graph, &opts_core).unwrap();
    assert_layouts_bit_exact(&l_def, &l_core);

    let eigen_opts = make_opts(&[
        ("nModes", JsValue::from_f64(2.0)),
        ("subspaceDim", JsValue::from_f64(12.0)),
        ("laplacianShift", JsValue::from_f64(2.0)),
    ]);
    let eig = js_smallest_laplacian_eigenpairs(&graph, &eigen_opts).unwrap();
    assert_eq!(eig.num_modes(), 2);

    let pmds_opts = make_opts(&[("tileNodes", JsValue::from_f64(64.0))]);
    assert!(JsPivotMds::new(&pmds_opts).is_ok());
    assert!(JsPivotMds::new(&make_opts(&[("tileNodes", JsValue::from_f64(0.0))])).is_err());
}

#[wasm_bindgen_test]
fn constraints_twin_declutter_and_refiner_options() {
    let arr = js_sys::Array::new();
    arr.push(&JsValue::from(
        JsSeparationConstraint::new(0.0, 1.0, 2.0).unwrap(),
    ));
    let mut coords = [2.0f32, 0.0];
    let proj_opts = make_opts(&[
        ("violationTol", JsValue::from_f64(1e-5)),
        ("splitLmTol", JsValue::from_f64(1e-6)),
    ]);
    js_project_1d(&mut coords, &arr, &proj_opts).unwrap();
    assert!(coords[1] - coords[0] >= 2.0 - 1e-5);

    let mut layout = JsLayout2d::from_coords(&[0.0, 1.0, 0.0, 0.0]).unwrap();
    js_project_layout_axis(
        &mut layout,
        &enum_js(LayoutAxis::Y as u32),
        &arr,
        &proj_opts,
    )
    .unwrap();
    let bad_proj = make_opts(&[("violationTol", JsValue::from_f64(-1e-4))]);
    assert!(js_project_1d(&mut coords, &arr, &bad_proj).is_err());

    let td_opts = make_opts(&[
        ("epsRel", JsValue::from_f64(1e-4)),
        ("degenerateDiagEps", JsValue::from_f64(1e-12)),
    ]);
    let mut dup_layout = JsLayout2d::from_coords(&[0.0, 0.0, 0.0, 0.0, 1.0, 1.0]).unwrap();
    assert!(JsTwinDeclutterer::new(&td_opts).is_ok());
    js_declutter_twins_2d(&mut dup_layout, &td_opts).unwrap();
    assert!(
        JsTwinDeclutterer::new(&make_opts(&[(
            "degenerateDiagEps",
            JsValue::from_f64(-1.0)
        )]))
        .is_err()
    );

    let graph = make_grid(3, 3);
    let ref_opts = make_opts(&[
        ("maxWeightRatio", JsValue::from_f64(100.0)),
        (
            "twoHopStrategy",
            make_opts(&[
                ("kind", JsValue::from_str("exactNonHubCsr")),
                ("nonHubDegreeThreshold", JsValue::from_f64(32.0)),
            ])
            .into(),
        ),
    ]);
    assert!(JsSpatialIntruderRefiner::new(&graph, &ref_opts).is_ok());
    let sampled_strat =
        egraph_wasm::pluggable_policies::JsTwoHopRefinerStrategy::sampled_capped(16, Some(32))
            .unwrap();
    assert_eq!(sampled_strat.kind(), "sampledCapped");
    assert_eq!(sampled_strat.max_2hop_per_node(), Some(16));
    assert_eq!(sampled_strat.non_hub_degree_threshold(), Some(32));
    let sampled_none =
        egraph_wasm::pluggable_policies::JsTwoHopRefinerStrategy::sampled_capped(16, None).unwrap();
    assert_eq!(sampled_none.non_hub_degree_threshold(), None);
    assert!(
        JsSpatialIntruderRefiner::new(
            &graph,
            &make_opts(&[(
                "twoHopStrategy",
                make_opts(&[("kind", JsValue::from_str("invalid"))]).into(),
            )])
        )
        .is_err()
    );
}

#[wasm_bindgen_test]
fn wave_2_to_4_solver_and_routine_fail_fast_validation() {
    let graph = make_grid(3, 3);
    let mut sgd2 = JsSgd2Solver::new(&graph, &JsValue::UNDEFINED).unwrap();
    assert!(sgd2.damping() > 0.0);
    assert!(sgd2.batch_size() > 0);
    assert!(sgd2.step_scale() > 0.0);
    assert!(sgd2.eps() > 0.0);
    assert!(sgd2.reset_schedule(&JsValue::UNDEFINED).is_ok());

    assert!(
        JsTsNetSolver::new(
            &graph,
            &make_opts(&[("minLambdaSum", JsValue::from_f64(0.0))])
        )
        .is_err()
    );
    assert!(
        JsGuMapSolver::new(
            &graph,
            &make_opts(&[("gradClamp", JsValue::from_f64(-1.0))])
        )
        .is_err()
    );
    assert!(
        JsLinLogSolver::new(
            &graph,
            &make_opts(&[("coulombEpsSq", JsValue::from_f64(-1.0))])
        )
        .is_err()
    );
    assert!(
        JsFruchtermanReingoldSolver::new(
            &graph,
            &make_opts(&[("bhEpsSq", JsValue::from_f64(-1.0))])
        )
        .is_err()
    );
    assert!(
        JsForceAtlas2Solver::new(&graph, &make_opts(&[("minSpeed", JsValue::from_f64(-1.0))]))
            .is_err()
    );
    assert!(
        JsYifanHuSolver::new(
            &graph,
            &make_opts(&[("maxCoarsenLevels", JsValue::from_f64(0.0))])
        )
        .is_err()
    );
    assert!(
        JsGemSolver::new(
            &graph,
            &make_opts(&[("minDistSq", JsValue::from_f64(-1.0))])
        )
        .is_err()
    );
    assert!(
        JsMaxentStressSolver::new(
            &graph,
            &make_opts(&[("collapsedSpanEps", JsValue::from_f64(-1.0))])
        )
        .is_err()
    );
    assert!(
        JsKamadaKawaiSolver::new(
            &graph,
            &make_opts(&[("maxNewtonStep", JsValue::from_f64(0.0))])
        )
        .is_err()
    );
    assert!(
        JsStressMajorizationSolver::from_graph(
            &graph,
            &make_opts(&[("backtrackAlphas", util::fixtures::f64_js(&[]))])
        )
        .is_err()
    );
    assert!(
        JsGripSolver::new(
            &graph,
            &make_opts(&[("treemapPadding", JsValue::from_f64(-1.0))])
        )
        .is_err()
    );
    assert!(
        JsSnapTFdpSolver::new(
            &graph,
            &make_opts(&[("maxAttrStep", JsValue::from_f64(0.0))])
        )
        .is_err()
    );

    let hw = [0.5f32; 4];
    let hh = [0.5f32; 4];
    assert!(
        JsPrismOverlapRemoval::new(
            &hw,
            &hh,
            &make_opts(&[("ssorOmega", JsValue::from_f64(2.5))])
        )
        .is_err()
    );
    assert!(
        JsGTreeOverlapRemoval::new(
            &hw,
            &hh,
            &make_opts(&[("minEdgeDist", JsValue::from_f64(-1.0))])
        )
        .is_err()
    );
    assert!(
        JsForbidOverlapRemoval::new(&hw, &hh, &make_opts(&[("sgd2Eps", JsValue::from_f64(0.0))]))
            .is_err()
    );
    assert!(JsSfcLayout::new(&graph, &make_opts(&[("maxOrder", JsValue::from_f64(0.0))])).is_err());

    let labels = u32_typed_js(&[0, 0, 0, 1, 1, 1, 2, 2, 2]);
    assert!(
        JsClusterRefineSolver::new(&labels, &make_opts(&[("geomEps", JsValue::from_f64(-1.0))]))
            .is_err()
    );
    assert!(
        JsGroupInABoxSolver::new(
            &graph,
            &labels,
            &make_opts(&[("geomEps", JsValue::from_f64(-1.0))])
        )
        .is_err()
    );
    assert!(
        JsBackboneSolver::new(
            &graph,
            &make_opts(&[("weightTieEps", JsValue::from_f64(-1.0))])
        )
        .is_err()
    );
    assert!(
        JsSelLayoutSolver::new(
            &graph,
            &make_opts(&[("unassignedEntropySentinel", JsValue::from_f64(f64::NAN))])
        )
        .is_err()
    );
    assert!(
        JsChebyshevDogKernel::new(
            &graph,
            &make_opts(&[("tailL1Tol", JsValue::from_f64(-1.0))])
        )
        .is_err()
    );
    assert!(
        JsAmgPcgSolver::from_graph_laplacian(
            &graph,
            &JsValue::UNDEFINED,
            None,
            &make_opts(&[("residualRecomputeInterval", JsValue::from_f64(0.0))])
        )
        .is_err()
    );
    assert!(
        js_compute_effective_resistances(
            &graph,
            &make_opts(&[("linkResistanceEps", JsValue::from_f64(-1.0))])
        )
        .is_err()
    );
    assert!(
        js_resistance_curvature_flow(
            &graph,
            &make_opts(&[("torusDegCvThreshold", JsValue::from_f64(-1.0))])
        )
        .is_err()
    );

    let knn = js_build_capped_12hop_knn(&graph, Some(4.0), &JsValue::UNDEFINED)
        .unwrap()
        .knn();
    assert!(
        js_compute_knn_probabilities(
            &knn,
            &[3.0; 9],
            &make_opts(&[("minProbSum", JsValue::from_f64(0.0))])
        )
        .is_err()
    );
    assert!(
        js_compute_fuzzy_simplicial_set(
            &knn,
            &make_opts(&[("fuzzyThreshold", JsValue::from_f64(-0.1))]),
            None,
            None
        )
        .is_err()
    );
    assert!(
        js_find_ab_params(
            None,
            None,
            &make_opts(&[("abFitNumSamples", JsValue::from_f64(0.0))])
        )
        .is_err()
    );
    let layout = JsLayout2d::init(9.0, &JsValue::from_f64(42.0), None).unwrap();
    assert!(
        js_cluster_area_faithfulness(
            &layout,
            &labels,
            &make_opts(&[("maxGridBins", JsValue::from_f64(0.0))])
        )
        .is_err()
    );
}
