use crate::util;

use egraph_wasm::csr_graph::JsGraph;
use egraph_wasm::enums::{ManifoldKind, MetricTarget};
use egraph_wasm::layout_buffers::{JsLayout2d, JsLayoutNd};
use egraph_wasm::layout3d::JsLayout3d;
use egraph_wasm::manifold::JsManifoldLayout2d;
use egraph_wasm::metrics_3d::{
    js_degree_constrained_gabriel_graph_edges_3d,
    js_degree_constrained_gabriel_graph_preservation_3d,
    js_degree_constrained_relative_neighborhood_edges_3d,
    js_degree_constrained_relative_neighborhood_preservation_3d, js_degree_gabriel_graph_edges_3d,
    js_degree_gabriel_graph_preservation_3d, js_degree_relative_neighborhood_edges_3d,
    js_degree_relative_neighborhood_preservation_3d,
};
use egraph_wasm::metrics_eval_dispatch::js_evaluate_metrics_2d;
use egraph_wasm::metrics_geometry::{
    js_degree_constrained_gabriel_graph_edges_2d,
    js_degree_constrained_gabriel_graph_preservation_2d,
    js_degree_constrained_relative_neighborhood_edges_2d,
    js_degree_constrained_relative_neighborhood_preservation_2d, js_degree_gabriel_graph_edges_2d,
    js_degree_gabriel_graph_preservation_2d, js_degree_relative_neighborhood_edges_2d,
    js_degree_relative_neighborhood_preservation_2d, js_dgg_preservation, js_drng_preservation,
};
use egraph_wasm::metrics_nd_manifold::{
    js_dc_gabriel_edges_manifold, js_dc_gabriel_edges_nd, js_dc_gabriel_pres_manifold,
    js_dc_gabriel_pres_nd, js_dc_rng_edges_manifold, js_dc_rng_edges_nd, js_dc_rng_pres_manifold,
    js_dc_rng_pres_nd, js_degree_gabriel_edges_manifold, js_degree_gabriel_edges_nd,
    js_degree_gabriel_pres_manifold, js_degree_gabriel_pres_nd, js_degree_rng_edges_manifold,
    js_degree_rng_edges_nd, js_degree_rng_pres_manifold, js_degree_rng_pres_nd,
};
use util::fixtures::{enum_js, make_opts, targets_js};
use wasm_bindgen::JsValue;
use wasm_bindgen_test::*;

#[wasm_bindgen_test]
fn degree_shape_metrics_2d_3d_nd_manifold_and_report() {
    let g = JsGraph::from_edge_list(
        6.0,
        &[0, 1, 0, 2, 0, 3, 0, 4, 1, 2, 2, 3, 3, 4, 4, 5],
        None,
        &JsValue::UNDEFINED,
        None,
    )
    .unwrap();
    let c2d = [
        0.0_f32, 0.0, 1.0, 0.0, 0.2, 1.0, -1.0, 0.2, 0.0, -1.0, 1.4, -1.0,
    ];
    let c3d = [
        0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.1, 0.2, 1.0, 0.2, -1.0, 0.2, 0.0, 0.0, -1.0, 0.3, 1.4, -1.0,
        0.1,
    ];
    let l2d = JsLayout2d::from_coords(&c2d).unwrap();
    let l3d = JsLayout3d::from_coords(&c3d).unwrap();
    let lnd = JsLayoutNd::from_coords(6.0, 3.0, &c3d).unwrap();
    let lmani = JsManifoldLayout2d::init(
        &enum_js(ManifoldKind::Spherical as u32),
        6.0,
        &make_opts(&[("seed", JsValue::from_f64(42.0))]),
    )
    .unwrap();

    // Legacy S_GG / S_RNG remain untouched
    assert!(js_dgg_preservation(&g, &l2d).unwrap().is_finite());
    assert!(js_drng_preservation(&g, &l2d).unwrap().is_finite());

    let sec_num = JsValue::from_f64(8.0);
    let sec_obj: JsValue = make_opts(&[("proximityNumSectors", JsValue::from_f64(8.0))]).into();

    let dgg2 = js_degree_gabriel_graph_preservation_2d(&g, &l2d, &JsValue::UNDEFINED).unwrap();
    let dgg2_8 = js_degree_gabriel_graph_preservation_2d(&g, &l2d, &sec_num).unwrap();
    let dgg2_obj = js_degree_gabriel_graph_preservation_2d(&g, &l2d, &sec_obj).unwrap();
    assert!((dgg2 - dgg2_8).abs() < 1e-12);
    assert!((dgg2 - dgg2_obj).abs() < 1e-12);

    let drng2 =
        js_degree_relative_neighborhood_preservation_2d(&g, &l2d, &JsValue::UNDEFINED).unwrap();
    let dcgg2 =
        js_degree_constrained_gabriel_graph_preservation_2d(&g, &l2d, &JsValue::UNDEFINED).unwrap();
    let dcrng2 =
        js_degree_constrained_relative_neighborhood_preservation_2d(&g, &l2d, &JsValue::UNDEFINED)
            .unwrap();
    for v in [dgg2, drng2, dcgg2, dcrng2] {
        assert!((0.0..=1.0).contains(&v));
    }

    for edges in [
        js_degree_gabriel_graph_edges_2d(&g, &l2d, &JsValue::UNDEFINED).unwrap(),
        js_degree_relative_neighborhood_edges_2d(&g, &l2d, &JsValue::UNDEFINED).unwrap(),
        js_degree_constrained_gabriel_graph_edges_2d(&g, &l2d, &JsValue::UNDEFINED).unwrap(),
        js_degree_constrained_relative_neighborhood_edges_2d(&g, &l2d, &JsValue::UNDEFINED)
            .unwrap(),
        js_degree_gabriel_graph_edges_3d(&g, &l3d, &JsValue::NULL).unwrap(),
        js_degree_relative_neighborhood_edges_3d(&g, &l3d, &JsValue::NULL).unwrap(),
        js_degree_constrained_gabriel_graph_edges_3d(&g, &l3d, &JsValue::NULL).unwrap(),
        js_degree_constrained_relative_neighborhood_edges_3d(&g, &l3d, &JsValue::NULL).unwrap(),
        js_degree_gabriel_edges_nd(&g, &lnd, &JsValue::NULL).unwrap(),
        js_degree_rng_edges_nd(&g, &lnd, &JsValue::NULL).unwrap(),
        js_dc_gabriel_edges_nd(&g, &lnd, &JsValue::NULL).unwrap(),
        js_dc_rng_edges_nd(&g, &lnd, &JsValue::NULL).unwrap(),
        js_degree_gabriel_edges_manifold(&g, &lmani, &JsValue::NULL).unwrap(),
        js_degree_rng_edges_manifold(&g, &lmani, &JsValue::NULL).unwrap(),
        js_dc_gabriel_edges_manifold(&g, &lmani, &JsValue::NULL).unwrap(),
        js_dc_rng_edges_manifold(&g, &lmani, &JsValue::NULL).unwrap(),
    ] {
        assert!(edges.len().is_multiple_of(2));
    }

    for v in [
        js_degree_gabriel_graph_preservation_3d(&g, &l3d, &JsValue::NULL).unwrap(),
        js_degree_relative_neighborhood_preservation_3d(&g, &l3d, &JsValue::NULL).unwrap(),
        js_degree_constrained_gabriel_graph_preservation_3d(&g, &l3d, &JsValue::NULL).unwrap(),
        js_degree_constrained_relative_neighborhood_preservation_3d(&g, &l3d, &JsValue::NULL)
            .unwrap(),
        js_degree_gabriel_pres_nd(&g, &lnd, &JsValue::NULL).unwrap(),
        js_degree_rng_pres_nd(&g, &lnd, &JsValue::NULL).unwrap(),
        js_dc_gabriel_pres_nd(&g, &lnd, &JsValue::NULL).unwrap(),
        js_dc_rng_pres_nd(&g, &lnd, &JsValue::NULL).unwrap(),
        js_degree_gabriel_pres_manifold(&g, &lmani, &JsValue::NULL).unwrap(),
        js_degree_rng_pres_manifold(&g, &lmani, &JsValue::NULL).unwrap(),
        js_dc_gabriel_pres_manifold(&g, &lmani, &JsValue::NULL).unwrap(),
        js_dc_rng_pres_manifold(&g, &lmani, &JsValue::NULL).unwrap(),
    ] {
        assert!((0.0..=1.0).contains(&v));
    }

    // evaluateMetrics + MetricReport
    let targets = targets_js(&[
        MetricTarget::DegreeRelativeNeighborhoodPreservation,
        MetricTarget::DegreeGabrielGraphPreservation,
        MetricTarget::DegreeConstrainedRelativeNeighborhoodPreservation,
        MetricTarget::DegreeConstrainedGabrielGraphPreservation,
    ]);
    let rep = js_evaluate_metrics_2d(
        &g,
        &l2d,
        &targets,
        &make_opts(&[("proximityNumSectors", JsValue::from_f64(12.0))]),
    )
    .unwrap();
    assert_eq!(rep.degree_gabriel_graph_preservation(), Some(dgg2));
    assert_eq!(rep.degree_relative_neighborhood_preservation(), Some(drng2));
    assert_eq!(
        rep.degree_constrained_gabriel_graph_preservation(),
        Some(dcgg2)
    );
    assert_eq!(
        rep.degree_constrained_relative_neighborhood_preservation(),
        Some(dcrng2)
    );
    let rec = rep.to_record().unwrap();
    assert_eq!(
        js_sys::Reflect::get(&rec, &"degreeGabrielGraphPreservation".into())
            .unwrap()
            .as_f64(),
        Some(dgg2)
    );

    // Boundary N=0, N=1, and invalid inputs
    let g0 = JsGraph::from_edge_list(0.0, &[], None, &JsValue::UNDEFINED, None).unwrap();
    let l0 = JsLayout2d::zeros(0.0).unwrap();
    assert_eq!(
        js_degree_gabriel_graph_preservation_2d(&g0, &l0, &JsValue::NULL).unwrap(),
        0.0
    );
    let g1 = JsGraph::from_edge_list(1.0, &[], None, &JsValue::UNDEFINED, None).unwrap();
    let l1 = JsLayout2d::zeros(1.0).unwrap();
    assert_eq!(
        js_degree_constrained_relative_neighborhood_preservation_2d(&g1, &l1, &JsValue::NULL)
            .unwrap(),
        1.0
    );

    assert!(js_degree_gabriel_graph_preservation_2d(&g, &l2d, &JsValue::from_f64(0.0)).is_err());
    assert!(js_degree_gabriel_graph_preservation_2d(&g, &l0, &JsValue::NULL).is_err());
}
