use egraph_core::{CsrGraph, IterativeSolver, Layout2d};

use crate::{
    DrGraphConfig, DrGraphSolver, GraphCneConfig, GraphCneSolver, LargeVisConfig, LargeVisSolver,
    PacmapGraphConfig, PacmapGraphSolver, SnapTFdpConfig, SnapTFdpSolver,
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
    let x: Vec<f64> = (0..n).map(|i| ((i % 4) as f64) * 0.5).collect();
    let y: Vec<f64> = (0..n).map(|i| ((i / 4) as f64) * 0.5).collect();
    Layout2d::from_xy(x, y).unwrap()
}

#[test]
fn all_embedding_solvers_accept_unit_and_scalar_edge_weights() {
    let (g_unit, g_f64, g_f32) = make_grid_graphs(4, 4);
    let n = g_unit.num_nodes();

    // DrGraphSolver
    {
        let cfg = DrGraphConfig::default().with_iterations(4).with_seed(7);
        let mut s_unit = DrGraphSolver::<Layout2d<f64>>::new(&g_unit, cfg.clone()).unwrap();
        let mut s_f64 = DrGraphSolver::<Layout2d<f64>>::new(&g_f64, cfg.clone()).unwrap();
        let mut s_f32 = DrGraphSolver::<Layout2d<f64>>::new(&g_f32, cfg).unwrap();
        let mut l_unit = init_layout(n);
        let mut l_f64 = init_layout(n);
        let mut l_f32 = init_layout(n);
        s_unit.run(&mut l_unit).unwrap();
        s_f64.run(&mut l_f64).unwrap();
        s_f32.run(&mut l_f32).unwrap();
        assert_eq!(l_unit.x(), l_f64.x());
        assert_eq!(l_unit.y(), l_f64.y());
        assert!(l_f32.x().iter().all(|v| v.is_finite()));
    }

    // LargeVisSolver
    {
        let cfg = LargeVisConfig::default().with_iterations(4).with_seed(11);
        let mut s_unit = LargeVisSolver::<Layout2d<f64>>::new(&g_unit, cfg.clone()).unwrap();
        let mut s_f64 = LargeVisSolver::<Layout2d<f64>>::new(&g_f64, cfg.clone()).unwrap();
        let mut s_f32 = LargeVisSolver::<Layout2d<f64>>::new(&g_f32, cfg).unwrap();
        let mut l_unit = init_layout(n);
        let mut l_f64 = init_layout(n);
        let mut l_f32 = init_layout(n);
        s_unit.run(&mut l_unit).unwrap();
        s_f64.run(&mut l_f64).unwrap();
        s_f32.run(&mut l_f32).unwrap();
        assert_eq!(l_unit.x(), l_f64.x());
        assert_eq!(l_unit.y(), l_f64.y());
        assert_eq!(l_unit.x(), l_f32.x());
        assert_eq!(l_unit.y(), l_f32.y());
    }

    // GraphCneSolver (both row_normalize = true and false)
    for row_normalize in [true, false] {
        let cfg = GraphCneConfig::default()
            .with_iterations(4)
            .with_row_normalize(row_normalize)
            .with_seed(13);
        let mut s_unit = GraphCneSolver::<Layout2d<f64>>::new(&g_unit, cfg.clone()).unwrap();
        let mut s_f64 = GraphCneSolver::<Layout2d<f64>>::new(&g_f64, cfg.clone()).unwrap();
        let mut s_f32 = GraphCneSolver::<Layout2d<f64>>::new(&g_f32, cfg).unwrap();
        let mut l_unit = init_layout(n);
        let mut l_f64 = init_layout(n);
        let mut l_f32 = init_layout(n);
        s_unit.run(&mut l_unit).unwrap();
        s_f64.run(&mut l_f64).unwrap();
        s_f32.run(&mut l_f32).unwrap();
        assert_eq!(l_unit.x(), l_f64.x());
        assert_eq!(l_unit.y(), l_f64.y());
        assert_eq!(l_unit.x(), l_f32.x());
        assert_eq!(l_unit.y(), l_f32.y());
    }

    // PacmapGraphSolver (new + with_landmark_distances)
    {
        let cfg = PacmapGraphConfig::default()
            .with_phase_iterations([2, 2, 2])
            .with_seed(17);
        let mut s_unit = PacmapGraphSolver::<Layout2d<f64>>::new(&g_unit, cfg.clone()).unwrap();
        let mut s_f64 = PacmapGraphSolver::<Layout2d<f64>>::new(&g_f64, cfg.clone()).unwrap();
        let mut l_unit = init_layout(n);
        let mut l_f64 = init_layout(n);
        s_unit.run(&mut l_unit).unwrap();
        s_f64.run(&mut l_f64).unwrap();
        assert_eq!(l_unit.x(), l_f64.x());
        assert_eq!(l_unit.y(), l_f64.y());

        let lm = vec![1.0_f64; n * 4];
        let mut sw_unit = PacmapGraphSolver::<Layout2d<f64>>::with_landmark_distances(
            &g_unit,
            &lm,
            4,
            cfg.clone(),
        )
        .unwrap();
        let mut sw_f64 =
            PacmapGraphSolver::<Layout2d<f64>>::with_landmark_distances(&g_f64, &lm, 4, cfg)
                .unwrap();
        let mut lw_unit = init_layout(n);
        let mut lw_f64 = init_layout(n);
        sw_unit.run(&mut lw_unit).unwrap();
        sw_f64.run(&mut lw_f64).unwrap();
        assert_eq!(lw_unit.x(), lw_f64.x());
        assert_eq!(lw_unit.y(), lw_f64.y());
    }

    // SnapTFdpSolver
    {
        let cfg = SnapTFdpConfig::default().with_iterations(4).with_seed(19);
        let mut s_unit = SnapTFdpSolver::<Layout2d<f64>>::new(&g_unit, cfg.clone()).unwrap();
        let mut s_f64 = SnapTFdpSolver::<Layout2d<f64>>::new(&g_f64, cfg.clone()).unwrap();
        let mut s_f32 = SnapTFdpSolver::<Layout2d<f64>>::new(&g_f32, cfg).unwrap();
        let mut l_unit = init_layout(n);
        let mut l_f64 = init_layout(n);
        let mut l_f32 = init_layout(n);
        s_unit.run(&mut l_unit).unwrap();
        s_f64.run(&mut l_f64).unwrap();
        s_f32.run(&mut l_f32).unwrap();
        assert_eq!(l_unit.x(), l_f64.x());
        assert_eq!(l_unit.y(), l_f64.y());
        assert_eq!(l_unit.x(), l_f32.x());
        assert_eq!(l_unit.y(), l_f32.y());
    }
}
