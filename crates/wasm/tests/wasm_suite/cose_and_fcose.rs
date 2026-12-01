use crate::util;

use egraph_wasm::compound_options::js_augment_graph_with_cluster_parents;
use egraph_wasm::cose::JsCoseSolver;
use egraph_wasm::csr_graph::JsGraph;
use egraph_wasm::enums::{CoseRepulsionBackend, FcoseQuality, SolverStatus};
use egraph_wasm::fcose::{JsFcoseDraftGenerator, JsFcoseSolver};
use egraph_wasm::layout_buffers::JsLayout2d;
use util::fixtures::{assert_layouts_bit_exact, enum_js, make_opts, u32_typed_js};
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_test::*;

fn i32_typed_js(vals: &[i32]) -> JsValue {
    js_sys::Int32Array::from(vals).into()
}

fn f32_typed_js(vals: &[f32]) -> JsValue {
    js_sys::Float32Array::from(vals).into()
}

#[wasm_bindgen_test]
fn cose_and_fcose_solvers_draft_and_validation() {
    let base = JsGraph::from_edge_list(
        6.0,
        &[0, 1, 1, 2, 3, 4, 4, 5, 2, 3],
        None,
        &JsValue::UNDEFINED,
        None,
    )
    .unwrap();
    let aug =
        js_augment_graph_with_cluster_parents(&base, &u32_typed_js(&[10, 10, 10, 20, 20, 20]))
            .unwrap();
    let aug_parents = js_sys::Reflect::get(&aug, &"parents".into()).unwrap();
    let parents_arr = aug_parents.dyn_ref::<js_sys::Int32Array>().unwrap();
    assert_eq!(parents_arr.to_vec(), vec![6, 6, 6, 7, 7, 7, -1, -1]);

    let graph = JsGraph::from_edge_list(
        8.0,
        &[0, 1, 1, 2, 3, 4, 4, 5, 2, 3],
        None,
        &JsValue::UNDEFINED,
        None,
    )
    .unwrap();

    // 1. CoSE step == run, Grid & Exact, containment + padding
    for backend in [CoseRepulsionBackend::Grid, CoseRepulsionBackend::Exact] {
        let opts = make_opts(&[
            ("parents", aug_parents.clone()),
            ("maxIterations", JsValue::from_f64(25.0)),
            ("idealEdgeLength", JsValue::from_f64(40.0)),
            ("padding", JsValue::from_f64(12.0)),
            ("repulsionBackend", enum_js(backend as u32)),
            ("seed", JsValue::from_f64(42.0)),
        ]);
        let mut s_step = JsCoseSolver::new(&graph, &opts).unwrap();
        let mut s_run = JsCoseSolver::new(&graph, &opts).unwrap();
        assert_eq!(s_step.num_nodes(), 8);
        assert_eq!(s_step.status(), SolverStatus::Initialized);
        assert_eq!(s_step.total_iterations(), Some(25));
        assert!(!s_step.is_finished());

        let mut l_step = JsLayout2d::zeros(8.0).unwrap();
        let mut l_run = JsLayout2d::zeros(8.0).unwrap();
        while !s_step.is_finished() {
            s_step.step(&mut l_step).unwrap();
        }
        let st = s_run.run(&mut l_run).unwrap();
        assert!(matches!(
            st,
            SolverStatus::Completed | SolverStatus::Converged
        ));
        assert_layouts_bit_exact(&l_step, &l_run);
        assert!(l_run.is_all_finite());
        assert_eq!(s_run.compound_bounds().unwrap().length(), 8);
    }

    // 2. CoSE incremental=true preserves layout and skips peeling + default seed=42 parity
    {
        let inc_opts = make_opts(&[
            ("parents", aug_parents.clone()),
            ("maxIterations", JsValue::from_f64(10.0)),
            ("incremental", JsValue::from_bool(true)),
        ]);
        let mut s_inc = JsCoseSolver::new(&graph, &inc_opts).unwrap();
        let mut l_inc = JsLayout2d::init(8.0, &JsValue::from_f64(7.0), Some(20.0)).unwrap();
        assert_eq!(
            s_inc.run_steps(&mut l_inc, 5.0).unwrap(),
            SolverStatus::Running
        );
        assert_eq!(s_inc.iteration(), 5);
        assert!(l_inc.is_all_finite());

        let mut c_def = JsCoseSolver::new(
            &graph,
            &make_opts(&[
                ("parents", aug_parents.clone()),
                ("maxIterations", JsValue::from_f64(8.0)),
            ]),
        )
        .unwrap();
        let mut c_42 = JsCoseSolver::new(
            &graph,
            &make_opts(&[
                ("parents", aug_parents.clone()),
                ("maxIterations", JsValue::from_f64(8.0)),
                ("seed", JsValue::from_f64(42.0)),
            ]),
        )
        .unwrap();
        let mut lc_def = JsLayout2d::zeros(8.0).unwrap();
        let mut lc_42 = JsLayout2d::zeros(8.0).unwrap();
        c_def.run(&mut lc_def).unwrap();
        c_42.run(&mut lc_42).unwrap();
        assert_layouts_bit_exact(&lc_def, &lc_42);
    }

    // 3. fCoSE DraftGenerator & FcoseSolver with constraints & incremental mode
    let fixed_arr = js_sys::Array::new();
    let fixed_item = js_sys::Array::of3(
        &JsValue::from_f64(0.0),
        &JsValue::from_f64(-100.0),
        &JsValue::from_f64(0.0),
    );
    fixed_arr.push(&fixed_item);

    let h_align = js_sys::Array::of1(&u32_typed_js(&[0, 1]));
    let v_align = js_sys::Array::of1(&u32_typed_js(&[3, 4]));

    let rel_h = js_sys::Array::of1(&make_opts(&[
        ("u", JsValue::from_f64(0.0)),
        ("v", JsValue::from_f64(3.0)),
        ("gap", JsValue::from_f64(50.0)),
    ]));
    let rel_v = js_sys::Array::of1(&js_sys::Array::of3(
        &JsValue::from_f64(3.0),
        &JsValue::from_f64(5.0),
        &JsValue::from_f64(30.0),
    ));

    let constraints = make_opts(&[
        ("fixed", fixed_arr.into()),
        ("horizontalAlignments", h_align.into()),
        ("verticalAlignments", v_align.into()),
        ("relativeHorizontal", rel_h.into()),
        ("relativeVertical", rel_v.into()),
    ]);

    let fcose_opts = make_opts(&[
        ("parents", aug_parents.clone()),
        ("quality", enum_js(FcoseQuality::Proof as u32)),
        ("maxIterations", JsValue::from_f64(15.0)),
        ("samplingSize", JsValue::from_f64(8.0)),
        ("seed", JsValue::from_f64(123.0)),
        ("constraints", constraints.clone().into()),
    ]);

    let mut draft_gen = JsFcoseDraftGenerator::new(&graph, &fcose_opts).unwrap();
    let draft = draft_gen.generate().unwrap();
    assert_eq!(draft.len(), 8);
    assert!(draft.is_all_finite());
    assert!((draft.x(0.0).unwrap() - (-100.0)).abs() < 1e-3);
    assert!((draft.y(0.0).unwrap() - 0.0).abs() < 1e-3);
    assert!((draft.y(0.0).unwrap() - draft.y(1.0).unwrap()).abs() < 1e-3);
    assert!((draft.x(3.0).unwrap() - draft.x(4.0).unwrap()).abs() < 1e-3);
    assert!(draft.x(3.0).unwrap() - draft.x(0.0).unwrap() >= 50.0 - 1e-3);
    assert!(draft.y(5.0).unwrap() - draft.y(3.0).unwrap() >= 30.0 - 1e-3);

    let mut f_step = JsFcoseSolver::new(&graph, &fcose_opts).unwrap();
    let mut f_run = JsFcoseSolver::new(&graph, &fcose_opts).unwrap();
    let mut lf_step = JsLayout2d::zeros(8.0).unwrap();
    let mut lf_run = JsLayout2d::zeros(8.0).unwrap();
    while !f_step.is_finished() {
        f_step.step(&mut lf_step).unwrap();
        assert!((lf_step.x(0.0).unwrap() - (-100.0)).abs() < 1e-3);
        assert!((lf_step.y(0.0).unwrap() - lf_step.y(1.0).unwrap()).abs() < 1e-3);
        assert!((lf_step.x(3.0).unwrap() - lf_step.x(4.0).unwrap()).abs() < 1e-3);
        assert!(lf_step.x(3.0).unwrap() - lf_step.x(0.0).unwrap() >= 50.0 - 1e-3);
        assert!(lf_step.y(5.0).unwrap() - lf_step.y(3.0).unwrap() >= 30.0 - 1e-3);
    }
    f_run.run(&mut lf_run).unwrap();
    assert_layouts_bit_exact(&lf_step, &lf_run);

    // 4. Fail-fast error paths
    assert!(
        JsCoseSolver::new(
            &graph,
            &make_opts(&[("maxIterations", JsValue::from_f64(0.0))])
        )
        .is_err()
    );
    assert!(
        JsFcoseSolver::new(
            &graph,
            &make_opts(&[("maxIterations", JsValue::from_f64(0.0))])
        )
        .is_err()
    );
    assert!(
        JsCoseSolver::new(
            &graph,
            &make_opts(&[("parents", i32_typed_js(&[1, 0, -1, -1, -1, -1, -1, -1]))]),
        )
        .is_err()
    );
    assert!(
        JsCoseSolver::new(&graph, &make_opts(&[("widths", f32_typed_js(&[-1.0; 8]))]),).is_err()
    );
    let legacy_rel_h = js_sys::Array::of1(&make_opts(&[
        ("left", JsValue::from_f64(0.0)),
        ("right", JsValue::from_f64(3.0)),
        ("gap", JsValue::from_f64(50.0)),
    ]));
    assert!(
        JsFcoseSolver::new(
            &graph,
            &make_opts(&[(
                "constraints",
                make_opts(&[("relativeHorizontal", legacy_rel_h.into())]).into()
            )]),
        )
        .is_err()
    );

    let short = JsLayout2d::zeros(3.0).unwrap();
    let mismatch_err = f_run.run_steps(&mut short.clone(), 0.0).unwrap_err();
    assert_eq!(
        js_sys::Reflect::get(&mismatch_err, &"code".into())
            .unwrap()
            .as_string(),
        Some("DimensionMismatch".to_owned())
    );
}
