use egraph_core::{CsrGraph, IterativeSolver, Layout2d};
use egraph_layout_force::{
    Exact, ForceAtlas2Config, ForceAtlas2Solver, YifanHuConfig, YifanHuSolver,
};
#[cfg(feature = "baselines")]
use egraph_layout_force::{
    FruchtermanReingoldConfig, FruchtermanReingoldSolver, GemConfig, GemSolver, LinLogConfig,
    LinLogSolver,
};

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
    let x: Vec<f64> = (0..n).map(|i| ((i % 4) as f64) * 1.2).collect();
    let y: Vec<f64> = (0..n).map(|i| ((i / 4) as f64) * 1.2).collect();
    Layout2d::from_xy(x, y).unwrap()
}

#[test]
fn force_atlas2_and_yifan_hu_accept_unit_edge_weights() {
    let (g_unit, g_f64, g_f32) = make_grid_graphs(4, 4);
    let n = g_unit.num_nodes();

    // ForceAtlas2Solver: new / with_backend / with_node_radii / with_node_radii_and_backend
    {
        let cfg = ForceAtlas2Config::default().with_iterations(5);
        let mut s_unit = ForceAtlas2Solver::<Layout2d<f64>>::new(&g_unit, cfg.clone()).unwrap();
        let mut s_f64 = ForceAtlas2Solver::<Layout2d<f64>>::new(&g_f64, cfg.clone()).unwrap();
        let mut s_unw =
            ForceAtlas2Solver::<Layout2d<f64>>::new_unweighted(&g_unit, cfg.clone()).unwrap();
        let mut s_f32 = ForceAtlas2Solver::<Layout2d<f64>>::new(&g_f32, cfg.clone()).unwrap();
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

        let radii = vec![0.5_f64; n];
        let mut sb = ForceAtlas2Solver::<Layout2d<f64>, Exact>::with_node_radii_and_backend(
            &g_unit,
            cfg.clone(),
            &radii,
            Exact::default(),
        )
        .unwrap();
        let mut sr =
            ForceAtlas2Solver::<Layout2d<f64>>::with_node_radii(&g_unit, cfg.clone(), &radii)
                .unwrap();
        let mut se =
            ForceAtlas2Solver::<Layout2d<f64>, Exact>::with_backend(&g_unit, cfg, Exact::default())
                .unwrap();
        let mut lb = init_layout(n);
        let mut lr = init_layout(n);
        let mut le = init_layout(n);
        sb.run(&mut lb).unwrap();
        sr.run(&mut lr).unwrap();
        se.run(&mut le).unwrap();
        assert!(lb.x().iter().all(|v| v.is_finite()));
        assert!(lr.x().iter().all(|v| v.is_finite()));
        assert!(le.x().iter().all(|v| v.is_finite()));
    }

    // YifanHuSolver: new / with_backend
    {
        let cfg = YifanHuConfig::default().with_max_iterations_per_level(5);
        let mut s_unit = YifanHuSolver::<Layout2d<f64>>::new(&g_unit, cfg.clone()).unwrap();
        let mut s_f64 = YifanHuSolver::<Layout2d<f64>>::new(&g_f64, cfg.clone()).unwrap();
        let mut s_unw =
            YifanHuSolver::<Layout2d<f64>>::new_unweighted(&g_unit, cfg.clone()).unwrap();
        let mut l_unit = init_layout(n);
        let mut l_f64 = init_layout(n);
        let mut l_unw = init_layout(n);
        s_unit.run(&mut l_unit).unwrap();
        s_f64.run(&mut l_f64).unwrap();
        s_unw.run(&mut l_unw).unwrap();
        assert_eq!(l_unit.x(), l_f64.x());
        assert_eq!(l_unit.y(), l_f64.y());
        assert_eq!(l_unit.x(), l_unw.x());
        assert_eq!(l_unit.y(), l_unw.y());

        let mut se =
            YifanHuSolver::<Layout2d<f64>, Exact>::with_backend(&g_unit, cfg, Exact::default())
                .unwrap();
        let mut le = init_layout(n);
        se.run(&mut le).unwrap();
        assert!(le.x().iter().all(|v| v.is_finite()));
    }
}

#[cfg(feature = "baselines")]
#[test]
fn baseline_force_solvers_accept_unit_edge_weights() {
    let (g_unit, g_f64, g_f32) = make_grid_graphs(4, 4);
    let n = g_unit.num_nodes();

    // LinLogSolver
    {
        let cfg = LinLogConfig::default().with_iterations(5);
        let mut s_unit = LinLogSolver::<Layout2d<f64>>::new(&g_unit, cfg.clone()).unwrap();
        let mut s_f64 = LinLogSolver::<Layout2d<f64>>::new(&g_f64, cfg.clone()).unwrap();
        let mut s_unw =
            LinLogSolver::<Layout2d<f64>>::new_unweighted(&g_unit, cfg.clone()).unwrap();
        let mut s_f32 = LinLogSolver::<Layout2d<f64>>::new(&g_f32, cfg.clone()).unwrap();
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

        let mut se =
            LinLogSolver::<Layout2d<f64>, Exact>::with_backend(&g_unit, cfg, Exact::default())
                .unwrap();
        let mut le = init_layout(n);
        se.run(&mut le).unwrap();
        assert!(le.x().iter().all(|v| v.is_finite()));
    }

    // FruchtermanReingoldSolver
    {
        let cfg = FruchtermanReingoldConfig::default()
            .with_iterations(5)
            .with_seed(23);
        let mut s_unit =
            FruchtermanReingoldSolver::<Layout2d<f64>>::new(&g_unit, cfg.clone()).unwrap();
        let mut s_f64 =
            FruchtermanReingoldSolver::<Layout2d<f64>>::new(&g_f64, cfg.clone()).unwrap();
        let mut s_unw =
            FruchtermanReingoldSolver::<Layout2d<f64>>::new_unweighted(&g_unit, cfg.clone())
                .unwrap();
        let mut l_unit = init_layout(n);
        let mut l_f64 = init_layout(n);
        let mut l_unw = init_layout(n);
        s_unit.run(&mut l_unit).unwrap();
        s_f64.run(&mut l_f64).unwrap();
        s_unw.run(&mut l_unw).unwrap();
        assert_eq!(l_unit.x(), l_f64.x());
        assert_eq!(l_unit.y(), l_f64.y());
        assert_eq!(l_unit.x(), l_unw.x());
        assert_eq!(l_unit.y(), l_unw.y());
    }

    // GemSolver
    {
        let cfg = GemConfig::default()
            .with_max_iterations(Some(5))
            .with_seed(29);
        let mut s_unit = GemSolver::<f64>::new(&g_unit, cfg.clone()).unwrap();
        let mut s_f64 = GemSolver::<f64>::new(&g_f64, cfg.clone()).unwrap();
        let mut s_unw = GemSolver::<f64>::new_unweighted(&g_unit, cfg).unwrap();
        let mut l_unit = init_layout(n);
        let mut l_f64 = init_layout(n);
        let mut l_unw = init_layout(n);
        s_unit.run(&mut l_unit).unwrap();
        s_f64.run(&mut l_f64).unwrap();
        s_unw.run(&mut l_unw).unwrap();
        assert_eq!(l_unit.x(), l_f64.x());
        assert_eq!(l_unit.y(), l_f64.y());
        assert_eq!(l_unit.x(), l_unw.x());
        assert_eq!(l_unit.y(), l_unw.y());
    }
}
