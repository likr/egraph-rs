use crate::util;

use egraph_wasm::csr_graph::JsGraph;
use egraph_wasm::enums::{ManifoldKind, MetricTarget, RtaWeighting};
use egraph_wasm::layout_buffers::JsLayout2d;
use egraph_wasm::manifold::JsManifoldLayout2d;
use egraph_wasm::metrics_crossings::{
    js_angular_resolution, js_aspect_ratio, js_crosslessness, js_edge_angle, js_layout_degeneracy,
    js_minimum_angle, js_minimum_angle_summary, js_node_resolution, js_sampled_crossing_number,
    js_sampled_crosslessness, js_sweep_crossing_angle, js_sweep_crossing_number,
};
use egraph_wasm::metrics_eval_dispatch::js_evaluate_metrics_2d;
use egraph_wasm::metrics_functions::{
    js_adjusted_patch_nig, js_adjusted_patch_nig_multiscale, js_ideal_edge_lengths,
    js_prism_distortion,
};
use egraph_wasm::metrics_geometry::{
    js_gabriel_graph_preservation, js_gabriel_graph_property, js_neighborhood_preservation_1hop,
    js_neighborhood_preservation_2hop, js_relative_neighborhood_preservation, js_sampled_np1,
    js_sampled_np2, js_sampled_scale_normalized_stress, js_scale_normalized_stress,
};
use egraph_wasm::metrics_nd_manifold::{
    js_gabriel_graph_edges_manifold, js_relative_neighborhood_edges_manifold,
};
use egraph_wasm::metrics_non_euclidean_crossings::js_torus_crossing_number_2d as js_torus_crossing_number;
use egraph_wasm::metrics_rta::{
    js_rta_2d as js_landmark_stratified_rta, js_rta_detail_2d as js_landmark_stratified_rta_detail,
    js_rta_from_landmarks_2d as js_landmark_stratified_rta_from_landmarks,
};
use util::fixtures::{enum_js, make_grid_4x4_with_layout, make_opts, targets_js, u32_typed_js};
use wasm_bindgen::JsValue;
use wasm_bindgen_test::*;

#[wasm_bindgen_test]
fn stress_and_crossings_and_torus() {
    // 4-cycle with crossing diagonals (K4 without one edge or K4 full).
    let k4 = JsGraph::from_edge_list(
        4.0,
        &[0, 1, 1, 2, 2, 3, 3, 0, 0, 2, 1, 3],
        None,
        &JsValue::UNDEFINED,
        None,
    )
    .expect("K4");
    let sq = JsLayout2d::from_coords(&[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]).expect("square");

    let sns_1 = js_scale_normalized_stress(&k4, &sq).expect("sns 1x");
    let sq_scaled =
        JsLayout2d::from_coords(&[0.0, 0.0, 50.0, 0.0, 50.0, 50.0, 0.0, 50.0]).expect("scaled");
    let sns_50 = js_scale_normalized_stress(&k4, &sq_scaled).expect("sns 50x");
    assert!((sns_1 - sns_50).abs() < 1e-6);

    let sampled_sns = js_sampled_scale_normalized_stress(
        &k4,
        &sq,
        &make_opts(&[
            ("numPivots", JsValue::from_f64(4.0)),
            ("seed", JsValue::from_f64(42.0)),
        ]),
    )
    .expect("sampled sns");
    assert!((sampled_sns - sns_1).abs() < 1e-6);

    assert_eq!(js_sweep_crossing_number(&k4, &sq).expect("crossings"), 1);
    assert!(
        js_sweep_crossing_angle(&k4, &sq)
            .expect("crossing angle")
            .abs()
            < 1e-6
    );
    assert_eq!(
        js_sampled_crossing_number(
            &k4,
            &sq,
            &make_opts(&[
                ("numSamples", JsValue::from_f64(100.0)),
                ("seed", JsValue::from_f64(42.0)),
            ]),
        )
        .expect("sampled crossing"),
        1.0
    );

    // Torus wrap crossing on [0, 1)^2.
    let two_edges =
        JsGraph::from_edge_list(4.0, &[0, 1, 2, 3], None, &JsValue::UNDEFINED, None).unwrap();
    let torus_layout = JsLayout2d::from_coords(&[0.9, 0.1, 0.1, 0.9, 0.9, 0.9, 0.1, 0.1]).unwrap();
    assert!(js_torus_crossing_number(&two_edges, &torus_layout).expect("torus") >= 1);
}

#[wasm_bindgen_test]
fn neighborhood_proximity_geometry_and_prism() {
    let (grid, layout) = make_grid_4x4_with_layout();
    assert!((js_neighborhood_preservation_1hop(&grid, &layout).unwrap() - 1.0).abs() < 1e-6);
    assert!((js_neighborhood_preservation_2hop(&grid, &layout).unwrap() - 1.0).abs() < 1e-6);
    let full_opts = make_opts(&[
        ("numSamples", JsValue::from_f64(16.0)),
        ("seed", JsValue::from_f64(42.0)),
    ]);
    assert_eq!(
        js_sampled_np1(&grid, &layout, &full_opts).unwrap(),
        js_neighborhood_preservation_1hop(&grid, &layout).unwrap()
    );
    assert_eq!(
        js_sampled_np2(&grid, &layout, &full_opts).unwrap(),
        js_neighborhood_preservation_2hop(&grid, &layout).unwrap()
    );
    let sub_opts = make_opts(&[
        ("numSamples", JsValue::from_f64(6.0)),
        ("seed", JsValue::from_f64(7.0)),
    ]);
    let snp1_a = js_sampled_np1(&grid, &layout, &sub_opts).unwrap();
    let snp1_b = js_sampled_np1(&grid, &layout, &sub_opts).unwrap();
    assert_eq!(snp1_a, snp1_b);
    assert!((0.0..=1.0).contains(&snp1_a));
    assert!(
        (js_relative_neighborhood_preservation(&grid, &layout, &JsValue::UNDEFINED).unwrap() - 1.0)
            .abs()
            < 1e-6
    );
    assert!(
        (js_gabriel_graph_preservation(&grid, &layout, &JsValue::UNDEFINED).unwrap() - 1.0).abs()
            < 1e-6
    );
    assert_eq!(js_gabriel_graph_property(&grid, &layout).unwrap(), 0.0);
    assert!((js_aspect_ratio(&layout).unwrap() - 1.0).abs() < 1e-6);
    assert!(js_node_resolution(&layout).unwrap() > 0.0);
    assert!(js_angular_resolution(&grid, &layout).unwrap() > 0.0);
    assert!(js_ideal_edge_lengths(&grid, &layout).unwrap().abs() < 1e-6);

    // edgeAngle vector checks
    let right = js_edge_angle(1.0, 0.0, 0.0, 1.0).expect("90 deg");
    assert!((right - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
    assert!(js_edge_angle(0.0, 0.0, 1.0, 0.0).is_none());
    assert!(js_edge_angle(f64::NAN, 0.0, 1.0, 0.0).is_none());

    // PRISM similarity invariance
    let mut scaled_coords = Vec::with_capacity(32);
    for i in 0..16 {
        let x = layout.x(i as f64).unwrap();
        let y = layout.y(i as f64).unwrap();
        scaled_coords.push(2.5 * x + 10.0);
        scaled_coords.push(2.5 * y - 3.0);
    }
    let adjusted = JsLayout2d::from_coords(&scaled_coords).unwrap();
    let dist = js_prism_distortion(&layout, &adjusted).expect("prism distortion");
    assert!(dist.sigma_dist() < 1e-5);
    assert!(dist.sigma_disp() < 1e-5);
}

#[wasm_bindgen_test]
fn crosslessness_minimum_angle_degeneracy_nig_and_rta() {
    let k4 = JsGraph::from_edge_list(
        4.0,
        &[0, 1, 1, 2, 2, 3, 3, 0, 0, 2, 1, 3],
        None,
        &JsValue::UNDEFINED,
        None,
    )
    .unwrap();
    let sq = JsLayout2d::from_coords(&[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]).unwrap();
    let expected_cl = 1.0 - (1.0_f64 / 3.0).sqrt();
    assert!((js_crosslessness(&k4, &sq).unwrap() - expected_cl).abs() < 1e-12);
    assert!(
        (js_sampled_crosslessness(
            &k4,
            &sq,
            &make_opts(&[
                ("numSamples", JsValue::from_f64(100.0)),
                ("seed", JsValue::from_f64(42.0)),
            ]),
        )
        .unwrap()
            - expected_cl)
            .abs()
            < 1e-12
    );

    let ma_sum = js_minimum_angle_summary(&k4, &sq).unwrap();
    assert!((ma_sum.a1() - js_minimum_angle(&k4, &sq).unwrap()).abs() < 1e-12);
    let ma_rec = ma_sum.to_record().unwrap();
    assert!(
        js_sys::Reflect::get(&ma_rec, &"a2".into())
            .unwrap()
            .as_f64()
            .is_some()
    );

    let deg = js_layout_degeneracy(&k4, &sq).unwrap();
    assert_eq!(deg.num_nodes(), 4);
    assert_eq!(deg.num_edges(), 6);
    assert_eq!(deg.duplicate_nodes_f32(), 0);
    assert_eq!(deg.zero_length_edges(), 0);
    assert!(!deg.is_bbox_degenerate());
    let deg_rec = deg.to_record().unwrap();
    assert_eq!(
        js_sys::Reflect::get(&deg_rec, &"duplicateNodesF32".into())
            .unwrap()
            .as_f64(),
        Some(0.0)
    );

    let nig = js_adjusted_patch_nig(
        &sq,
        &u32_typed_js(&[0, 0, 1, 1]),
        &make_opts(&[
            ("patchRadius", JsValue::from_f64(16.0)),
            ("canvasSize", JsValue::from_f64(2048.0)),
            ("seed", JsValue::from_f64(42.0)),
        ]),
    )
    .unwrap();
    let nig_ms = js_adjusted_patch_nig_multiscale(
        &sq,
        &u32_typed_js(&[0, 0, 1, 1]),
        &make_opts(&[
            ("radii", js_sys::Uint32Array::from(&[16u32, 32][..]).into()),
            ("canvasSize", JsValue::from_f64(2048.0)),
            ("seed", JsValue::from_f64(42.0)),
        ]),
    )
    .unwrap();
    assert!((nig_ms[0] - nig).abs() < 1e-12);

    let (grid, grid_layout) = make_grid_4x4_with_layout();
    let rta_opts = make_opts(&[
        ("numLandmarks", JsValue::from_f64(4.0)),
        ("numTriplets", JsValue::from_f64(10000.0)),
        ("minDegree", JsValue::from_f64(2.0)),
        ("seed", JsValue::from_f64(42.0)),
    ]);
    let rta = js_landmark_stratified_rta(&grid, &grid_layout, &rta_opts).unwrap();
    let rta_det = js_landmark_stratified_rta_detail(&grid, &grid_layout, &rta_opts).unwrap();
    assert!((rta_det.rta() - rta).abs() < 1e-12);
    assert!(rta_det.is_exact());
    let rta_rec = rta_det.to_record().unwrap();
    assert_eq!(
        js_sys::Reflect::get(&rta_rec, &"isExact".into())
            .unwrap()
            .as_bool(),
        Some(true)
    );
    let rta_tbl = js_landmark_stratified_rta_from_landmarks(
        &sq,
        &u32_typed_js(&[0, 2]),
        &u32_typed_js(&[0, 1, 2, 1, 2, 1, 0, 1]),
        &make_opts(&[
            ("numTriplets", JsValue::from_f64(1000.0)),
            ("seed", JsValue::from_f64(42.0)),
        ]),
    )
    .unwrap();
    assert!(rta_tbl.is_exact());

    let targets = targets_js(&[
        MetricTarget::Crosslessness,
        MetricTarget::SampledCrosslessness,
        MetricTarget::MinimumAngle,
        MetricTarget::MinimumAngleA1,
        MetricTarget::LayoutDegeneracy,
        MetricTarget::AdjustedPatchNig,
        MetricTarget::LandmarkStratifiedRta,
    ]);
    let k4_labels_js = u32_typed_js(&[0, 0, 1, 1]);
    let rep = js_evaluate_metrics_2d(
        &k4,
        &sq,
        &targets,
        &make_opts(&[
            ("numSamples", JsValue::from_f64(100.0)),
            ("seed", JsValue::from_f64(42.0)),
            ("labels", k4_labels_js),
            ("numLandmarks", JsValue::from_f64(4.0)),
            ("numTriplets", JsValue::from_f64(1000.0)),
            ("minDegree", JsValue::from_f64(1.0)),
            ("patchRadius", JsValue::from_f64(16.0)),
            ("canvasSize", JsValue::from_f64(2048.0)),
        ]),
    )
    .unwrap();
    assert!((rep.crosslessness().unwrap() - expected_cl).abs() < 1e-12);
    assert!(rep.minimum_angle().is_some());
    assert!(rep.minimum_angle_a1().is_some());
    assert_eq!(rep.layout_degeneracy(), Some(0.0));
    assert!(rep.adjusted_patch_nig().is_some());
    assert!(rep.landmark_stratified_rta().is_some());
    assert!(rep.cluster_area_faithfulness().is_none());

    let need_labels = targets_js(&[MetricTarget::AdjustedPatchNig]);
    assert!(js_evaluate_metrics_2d(&k4, &sq, &need_labels, &JsValue::UNDEFINED).is_err());
}

#[wasm_bindgen_test]
fn rta_weighting_modes_low_budget_and_boundary_continuity() {
    let edges: Vec<u32> = (0..15u32).flat_map(|i| [i, i + 1]).collect();
    let path16 = JsGraph::from_edge_list(16.0, &edges, None, &JsValue::UNDEFINED, None).unwrap();
    let mut coords = Vec::with_capacity(32);
    for i in 0..16 {
        let x = if i < 8 {
            i as f32
        } else {
            (15 - i) as f32 + 0.1
        };
        coords.push(x);
        coords.push(0.0);
    }
    let folded16 = JsLayout2d::from_coords(&coords).unwrap();

    let opts_default = make_opts(&[
        ("numLandmarks", JsValue::from_f64(4.0)),
        ("numTriplets", JsValue::from_f64(10000.0)),
        ("minDegree", JsValue::from_f64(1.0)),
        ("seed", JsValue::from_f64(42.0)),
    ]);
    let opts_micro = make_opts(&[
        ("numLandmarks", JsValue::from_f64(4.0)),
        ("numTriplets", JsValue::from_f64(10000.0)),
        ("minDegree", JsValue::from_f64(1.0)),
        ("seed", JsValue::from_f64(42.0)),
        (
            "rtaWeighting",
            enum_js(RtaWeighting::MicroPopulation as u32),
        ),
    ]);
    let opts_macro = make_opts(&[
        ("numLandmarks", JsValue::from_f64(4.0)),
        ("numTriplets", JsValue::from_f64(10000.0)),
        ("minDegree", JsValue::from_f64(1.0)),
        ("seed", JsValue::from_f64(42.0)),
        ("rtaWeighting", enum_js(RtaWeighting::MacroOctave as u32)),
    ]);

    let det_def = js_landmark_stratified_rta_detail(&path16, &folded16, &opts_default).unwrap();
    let det_micro = js_landmark_stratified_rta_detail(&path16, &folded16, &opts_micro).unwrap();
    let det_macro = js_landmark_stratified_rta_detail(&path16, &folded16, &opts_macro).unwrap();
    assert_eq!(det_def.rta(), det_micro.rta());
    assert!(det_micro.is_exact());
    assert!(det_macro.is_exact());
    assert!(det_macro.num_strata() > 1);
    assert!((det_micro.rta() - det_macro.rta()).abs() > 1e-4);

    let rta_macro_scalar = js_landmark_stratified_rta(&path16, &folded16, &opts_macro).unwrap();
    assert!((rta_macro_scalar - det_macro.rta()).abs() < 1e-12);

    let eval_rep = js_evaluate_metrics_2d(
        &path16,
        &folded16,
        &targets_js(&[MetricTarget::LandmarkStratifiedRta]),
        &opts_macro,
    )
    .unwrap();
    assert!((eval_rep.landmark_stratified_rta().unwrap() - det_macro.rta()).abs() < 1e-12);

    // Boundary continuity across exact vs sampled threshold.
    let sampled_micro = js_landmark_stratified_rta(
        &path16,
        &folded16,
        &make_opts(&[
            ("numLandmarks", JsValue::from_f64(4.0)),
            (
                "numTriplets",
                JsValue::from_f64((det_micro.num_triplets() - 1) as f64),
            ),
            ("minDegree", JsValue::from_f64(1.0)),
            ("seed", JsValue::from_f64(42.0)),
            (
                "rtaWeighting",
                enum_js(RtaWeighting::MicroPopulation as u32),
            ),
        ]),
    )
    .unwrap();
    assert!((sampled_micro - det_micro.rta()).abs() < 0.1);

    // Low budget numTriplets < numStrata under both modes.
    for w in [RtaWeighting::MicroPopulation, RtaWeighting::MacroOctave] {
        let low = js_landmark_stratified_rta_detail(
            &path16,
            &folded16,
            &make_opts(&[
                ("numLandmarks", JsValue::from_f64(4.0)),
                ("numTriplets", JsValue::from_f64(2.0)),
                ("minDegree", JsValue::from_f64(1.0)),
                ("seed", JsValue::from_f64(42.0)),
                ("rtaWeighting", enum_js(w as u32)),
            ]),
        )
        .unwrap();
        assert!(!low.is_exact());
        assert!((0.0..=1.0).contains(&low.rta()));
    }

    // Landmark-table API with MacroOctave.
    let tbl_det = js_landmark_stratified_rta_from_landmarks(
        &folded16,
        &u32_typed_js(&[0, 15]),
        &u32_typed_js(&[
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15, 14, 13, 12, 11, 10, 9, 8, 7,
            6, 5, 4, 3, 2, 1, 0,
        ]),
        &make_opts(&[
            ("numTriplets", JsValue::from_f64(10000.0)),
            ("seed", JsValue::from_f64(42.0)),
            ("rtaWeighting", enum_js(RtaWeighting::MacroOctave as u32)),
        ]),
    )
    .unwrap();
    assert!(tbl_det.is_exact());
    assert!((0.0..=1.0).contains(&tbl_det.rta()));

    // Invalid rtaWeighting rejected without panic.
    let bad_opts = make_opts(&[("rtaWeighting", JsValue::from_str("macro"))]);
    assert!(js_landmark_stratified_rta(&path16, &folded16, &bad_opts).is_err());
    assert!(
        js_evaluate_metrics_2d(
            &path16,
            &folded16,
            &targets_js(&[MetricTarget::LandmarkStratifiedRta]),
            &bad_opts,
        )
        .is_err()
    );
}

#[wasm_bindgen_test]
fn crosslessness_directed_reciprocal_regression() {
    // 1. Single reciprocal pair: c_max == 0 -> crosslessness == 1.0.
    let g_pair = JsGraph::from_edge_list(
        2.0,
        &[0, 1, 1, 0],
        None,
        &JsValue::from_bool(true),
        Some(true),
    )
    .unwrap();
    let l_pair = JsLayout2d::from_coords(&[0.0, 0.0, 1.0, 0.0]).unwrap();
    assert_eq!(js_crosslessness(&g_pair, &l_pair).unwrap(), 1.0);
    assert_eq!(
        js_sampled_crosslessness(
            &g_pair,
            &l_pair,
            &make_opts(&[
                ("numSamples", JsValue::from_f64(32.0)),
                ("seed", JsValue::from_f64(42.0)),
            ]),
        )
        .unwrap(),
        1.0
    );

    // 2. Reciprocal 3-leaf star: adj_pairs > total_pairs, yet c_max == 0 -> crosslessness == 1.0.
    let g_star = JsGraph::from_edge_list(
        4.0,
        &[0, 1, 1, 0, 0, 2, 2, 0, 0, 3, 3, 0],
        None,
        &JsValue::from_bool(true),
        Some(true),
    )
    .unwrap();
    let l_star = JsLayout2d::from_coords(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, -1.0, 0.0]).unwrap();
    assert_eq!(js_crosslessness(&g_star, &l_star).unwrap(), 1.0);
    assert_eq!(
        js_sampled_crosslessness(
            &g_star,
            &l_star,
            &make_opts(&[
                ("numSamples", JsValue::from_f64(64.0)),
                ("seed", JsValue::from_f64(42.0)),
            ]),
        )
        .unwrap(),
        1.0
    );

    // 3. 4-node 6-edge directed graph: adj_pairs (16) > total_pairs (15), c_max = 1, c = 1 -> 0.0.
    let g_dir4 = JsGraph::from_edge_list(
        4.0,
        &[0, 1, 0, 3, 1, 3, 3, 0, 3, 1, 3, 2],
        None,
        &JsValue::from_bool(true),
        Some(true),
    )
    .unwrap();
    let l_dir4 = JsLayout2d::from_coords(&[0.0, 0.0, 2.0, 2.0, 0.0, 2.0, 2.0, 0.0]).unwrap();
    assert_eq!(js_sweep_crossing_number(&g_dir4, &l_dir4).unwrap(), 1);
    assert_eq!(js_crosslessness(&g_dir4, &l_dir4).unwrap(), 0.0);
    assert_eq!(
        js_sampled_crosslessness(
            &g_dir4,
            &l_dir4,
            &make_opts(&[
                ("numSamples", JsValue::from_f64(100.0)),
                ("seed", JsValue::from_f64(42.0)),
            ]),
        )
        .unwrap(),
        0.0
    );
}

#[wasm_bindgen_test]
fn gabriel_and_relative_neighborhood_edges_manifold() {
    let init_opts = make_opts(&[
        ("seed", JsValue::from_f64(42.0)),
        ("scale", JsValue::from_f64(0.35)),
    ]);
    for kind in [
        ManifoldKind::HyperbolicPoincare,
        ManifoldKind::HyperbolicLorentz,
        ManifoldKind::Spherical,
        ManifoldKind::Torus2d,
    ] {
        let ml = JsManifoldLayout2d::init(&enum_js(kind as u32), 8.0, &init_opts).unwrap();
        let gg = js_gabriel_graph_edges_manifold(&ml).unwrap();
        let rng = js_relative_neighborhood_edges_manifold(&ml).unwrap();
        assert!(!gg.is_empty() && gg.len().is_multiple_of(2));
        assert!(!rng.is_empty() && rng.len().is_multiple_of(2));
        assert!(rng.len() <= gg.len());
    }
}
