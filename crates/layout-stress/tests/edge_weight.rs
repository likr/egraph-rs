use egraph_core::{CsrGraph, IterativeSolver, Layout2d};
use egraph_layout_stress::{
    EuclideanPcg, GeodesicGradient, KamadaKawaiConfig, KamadaKawaiSolver, StressMajorizationConfig,
    StressMajorizationSolver,
};
#[cfg(feature = "baselines")]
use egraph_layout_stress::{Exact, MaxentStressConfig, MaxentStressSolver};

fn make_grid_graphs(rows: usize, cols: usize) -> (CsrGraph<()>, CsrGraph<f64>, CsrGraph<f32>) {
    let n = rows * cols;
    let mut edges = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let u = (r * cols + c) as u32;
            if c + 1 < cols {
                edges.push((u, u + 1));
            }
            if r + 1 < rows {
                edges.push((u, u + cols as u32));
            }
        }
    }
    let g_unit = CsrGraph::<()>::from_unweighted_edges(n, &edges, false, false).unwrap();
    let g_f64 = CsrGraph::<f64>::from_edges(n, &edges, None, false, false).unwrap();
    let w_f32 = vec![1.0_f32; edges.len()];
    let g_f32 = CsrGraph::<f32>::from_edges(n, &edges, Some(&w_f32), false, false).unwrap();
    (g_unit, g_f64, g_f32)
}

fn init_layout(n: usize) -> Layout2d<f64> {
    let x: Vec<f64> = (0..n).map(|i| ((i % 3) as f64) * 1.1 + 0.1).collect();
    let y: Vec<f64> = (0..n).map(|i| ((i / 3) as f64) * 0.9 - 0.2).collect();
    Layout2d::from_xy(x, y).unwrap()
}

#[test]
fn stress_majorization_and_kamada_kawai_accept_unit_edge_weights() {
    let (g_unit, g_f64, g_f32) = make_grid_graphs(3, 3);
    let n = g_unit.num_nodes();

    // StressMajorizationSolver
    {
        let cfg = StressMajorizationConfig::default().with_max_iterations(5);
        let mut s_unit =
            StressMajorizationSolver::<Layout2d<f64>>::new(&g_unit, cfg.clone()).unwrap();
        let mut s_f64 =
            StressMajorizationSolver::<Layout2d<f64>>::from_graph(&g_f64, cfg.clone()).unwrap();
        let mut s_unw =
            StressMajorizationSolver::<Layout2d<f64>>::from_unweighted_graph(&g_unit, cfg.clone())
                .unwrap();
        let mut s_f32 =
            StressMajorizationSolver::<Layout2d<f64>>::new(&g_f32, cfg.clone()).unwrap();
        let mut l_unit = init_layout(n);
        let mut l_f64 = init_layout(n);
        let mut l_unw = init_layout(n);
        let mut l_f32 = init_layout(n);
        s_unit.run(&mut l_unit).unwrap();
        s_f64.run(&mut l_f64).unwrap();
        s_unw.run(&mut l_unw).unwrap();
        s_f32.run(&mut l_f32).unwrap();
        assert_eq!(l_unit.x(), l_f64.x());
        assert_eq!(l_unit.y(), l_f64.y());
        assert_eq!(l_unit.x(), l_unw.x());
        assert_eq!(l_unit.y(), l_unw.y());
        assert_eq!(l_unit.x(), l_f32.x());
        assert_eq!(l_unit.y(), l_f32.y());

        let mut sr =
            StressMajorizationSolver::<Layout2d<f64>, GeodesicGradient>::from_graph_riemannian(
                &g_unit,
                cfg.clone(),
            )
            .unwrap();
        let mut sp = StressMajorizationSolver::<Layout2d<f64>, EuclideanPcg>::new_with_strategy(
            &g_unit,
            cfg,
            EuclideanPcg::default(),
        )
        .unwrap();
        let mut lr = init_layout(n);
        let mut lp = init_layout(n);
        sr.run(&mut lr).unwrap();
        sp.run(&mut lp).unwrap();
        assert_eq!(lp.x(), l_unit.x());
        assert!(lr.x().iter().all(|v| v.is_finite()));
    }

    // KamadaKawaiSolver
    {
        let cfg = KamadaKawaiConfig::default().with_max_iterations(Some(10));
        let mut s_unit = KamadaKawaiSolver::<Layout2d<f64>>::new(&g_unit, cfg.clone()).unwrap();
        let mut s_f64 =
            KamadaKawaiSolver::<Layout2d<f64>>::from_graph(&g_f64, cfg.clone()).unwrap();
        let mut s_unw =
            KamadaKawaiSolver::<Layout2d<f64>>::from_unweighted_graph(&g_unit, cfg.clone())
                .unwrap();
        let mut s_f32 = KamadaKawaiSolver::<Layout2d<f64>>::new(&g_f32, cfg).unwrap();
        let mut l_unit = init_layout(n);
        let mut l_f64 = init_layout(n);
        let mut l_unw = init_layout(n);
        let mut l_f32 = init_layout(n);
        s_unit.run(&mut l_unit).unwrap();
        s_f64.run(&mut l_f64).unwrap();
        s_unw.run(&mut l_unw).unwrap();
        s_f32.run(&mut l_f32).unwrap();
        assert_eq!(l_unit.x(), l_f64.x());
        assert_eq!(l_unit.y(), l_f64.y());
        assert_eq!(l_unit.x(), l_unw.x());
        assert_eq!(l_unit.y(), l_unw.y());
        assert_eq!(l_unit.x(), l_f32.x());
        assert_eq!(l_unit.y(), l_f32.y());
    }
}

#[cfg(feature = "baselines")]
#[test]
fn maxent_stress_accepts_unit_edge_weights() {
    let (g_unit, g_f64, g_f32) = make_grid_graphs(3, 3);
    let n = g_unit.num_nodes();
    let cfg = MaxentStressConfig::default()
        .with_stages(2)
        .with_steps_per_stage(3);

    let mut s_unit = MaxentStressSolver::<Layout2d<f64>>::new(&g_unit, cfg.clone()).unwrap();
    let mut s_f64 = MaxentStressSolver::<Layout2d<f64>>::from_graph(&g_f64, cfg.clone()).unwrap();
    let mut s_unw =
        MaxentStressSolver::<Layout2d<f64>>::from_unweighted_graph(&g_unit, cfg.clone()).unwrap();
    let mut s_f32 = MaxentStressSolver::<Layout2d<f64>>::new(&g_f32, cfg.clone()).unwrap();
    let mut se = MaxentStressSolver::<Layout2d<f64>, Exact>::new_with_backend(
        &g_unit,
        cfg,
        Exact::default(),
    )
    .unwrap();
    let mut l_unit = init_layout(n);
    let mut l_f64 = init_layout(n);
    let mut l_unw = init_layout(n);
    let mut l_f32 = init_layout(n);
    let mut le = init_layout(n);
    s_unit.run(&mut l_unit).unwrap();
    s_f64.run(&mut l_f64).unwrap();
    s_unw.run(&mut l_unw).unwrap();
    s_f32.run(&mut l_f32).unwrap();
    se.run(&mut le).unwrap();
    assert_eq!(l_unit.x(), l_f64.x());
    assert_eq!(l_unit.y(), l_f64.y());
    assert_eq!(l_unit.x(), l_unw.x());
    assert_eq!(l_unit.y(), l_unw.y());
    assert_eq!(l_unit.x(), l_f32.x());
    assert_eq!(l_unit.y(), l_f32.y());
    assert!(le.x().iter().all(|v| v.is_finite()));
}
