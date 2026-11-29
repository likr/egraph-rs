use std::collections::VecDeque;

use egraph_core::{Graph, IterativeSolver, Layout2d, Scalar};

use super::ortmann::{OrtmannSparseProblem, build_ortmann_sparse_problem};
use super::solver::SgdSolver;
use super::variant_config::{OrtmannPivotStrategy, OrtmannSparseStressConfig};

fn make_grid_with_diagonals(rows: usize, cols: usize) -> Graph<f64> {
    let n = rows * cols;
    let mut edges = Vec::new();
    let mut weights = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let u = (r * cols + c) as u32;
            if c + 1 < cols {
                edges.push((u, u + 1));
                weights.push(1.0);
            }
            if r + 1 < rows {
                edges.push((u, u + cols as u32));
                weights.push(1.25);
            }
            if r + 1 < rows && c + 1 < cols {
                edges.push((u, u + cols as u32 + 1));
                weights.push(1.5);
            }
        }
    }
    Graph::<f64>::from_edges(n, &edges, Some(&weights), false, false).unwrap()
}

fn make_unweighted_grid(rows: usize, cols: usize) -> Graph<()> {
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
    Graph::<()>::from_unweighted_edges(n, &edges, false, false).unwrap()
}

fn bfs_u32(g: &Graph<()>, src: usize) -> Vec<u32> {
    let n = g.num_nodes();
    let mut dist = vec![u32::MAX; n];
    let mut q = VecDeque::new();
    dist[src] = 0;
    q.push_back(src);
    while let Some(u) = q.pop_front() {
        let nd = dist[u] + 1;
        for &v in g.neighbors(u) {
            let vi = v as usize;
            if dist[vi] == u32::MAX {
                dist[vi] = nd;
                q.push_back(vi);
            }
        }
    }
    dist
}

fn assert_solvers_bit_exact<S: Scalar>(
    a: &SgdSolver<Layout2d<S>>,
    b: &SgdSolver<Layout2d<S>>,
    n: usize,
) {
    assert_eq!(a.eta_bounds(), b.eta_bounds());
    let pairs_a: Vec<_> = a.iter_pairs().collect();
    let pairs_b: Vec<_> = b.iter_pairs().collect();
    assert_eq!(pairs_a, pairs_b);

    let mut a_run = a.clone();
    let mut b_run = b.clone();
    let mut la = Layout2d::<S>::init(n, 42, 2.0).unwrap();
    let mut lb = Layout2d::<S>::init(n, 42, 2.0).unwrap();
    a_run.run(&mut la).unwrap();
    b_run.run(&mut lb).unwrap();
    assert_eq!(la.x(), lb.x());
    assert_eq!(la.y(), lb.y());
}

#[test]
fn direct_ortmann_storage_matches_problem_ir_bit_exact() {
    let g_unweighted = make_unweighted_grid(5, 6);
    let g_weighted = make_grid_with_diagonals(5, 6);
    let n = g_unweighted.num_nodes();

    for strategy in [
        OrtmannPivotStrategy::MaxMinSp,
        OrtmannPivotStrategy::MaxMinRandomSp,
        OrtmannPivotStrategy::KMeansSp,
    ] {
        let cfg = OrtmannSparseStressConfig::new()
            .with_num_pivots(6)
            .with_pivot_strategy(strategy)
            .with_iterations(8)
            .with_seed(17)
            .with_eta_max(Some(4.0))
            .with_eta_min(Some(0.05));

        // Unweighted f64 & f32
        let prob_u64 = build_ortmann_sparse_problem::<(), f64>(&g_unweighted, cfg.clone()).unwrap();
        let ref_u64 =
            SgdSolver::<Layout2d<f64>>::ortmann_sparse_stress_from_problem(&prob_u64, cfg.clone())
                .unwrap();
        let dir_u64 =
            SgdSolver::<Layout2d<f64>>::ortmann_sparse_stress(&g_unweighted, cfg.clone()).unwrap();
        assert_solvers_bit_exact(&ref_u64, &dir_u64, n);

        let prob_u32 = build_ortmann_sparse_problem::<(), f32>(&g_unweighted, cfg.clone()).unwrap();
        let ref_u32 =
            SgdSolver::<Layout2d<f32>>::ortmann_sparse_stress_from_problem(&prob_u32, cfg.clone())
                .unwrap();
        let dir_u32 =
            SgdSolver::<Layout2d<f32>>::ortmann_sparse_stress(&g_unweighted, cfg.clone()).unwrap();
        assert_solvers_bit_exact(&ref_u32, &dir_u32, n);

        // Weighted f64 & f32
        let prob_w64 = build_ortmann_sparse_problem::<f64, f64>(&g_weighted, cfg.clone()).unwrap();
        let ref_w64 =
            SgdSolver::<Layout2d<f64>>::ortmann_sparse_stress_from_problem(&prob_w64, cfg.clone())
                .unwrap();
        let dir_w64 =
            SgdSolver::<Layout2d<f64>>::ortmann_sparse_stress(&g_weighted, cfg.clone()).unwrap();
        assert_solvers_bit_exact(&ref_w64, &dir_w64, n);

        let prob_w32 = build_ortmann_sparse_problem::<f64, f32>(&g_weighted, cfg.clone()).unwrap();
        let ref_w32 =
            SgdSolver::<Layout2d<f32>>::ortmann_sparse_stress_from_problem(&prob_w32, cfg.clone())
                .unwrap();
        let dir_w32 = SgdSolver::<Layout2d<f32>>::ortmann_sparse_stress(&g_weighted, cfg).unwrap();
        assert_solvers_bit_exact(&ref_w32, &dir_w32, n);
    }

    // from_pivots (f64, u32, u16, u8) parity
    let pivots = [0u32, 5, 14, 24, 29];
    let mut dists_u32 = Vec::with_capacity(pivots.len() * n);
    for &p in &pivots {
        dists_u32.extend(bfs_u32(&g_unweighted, p as usize));
    }
    let dists_u16: Vec<u16> = dists_u32
        .iter()
        .map(|&d| if d == u32::MAX { u16::MAX } else { d as u16 })
        .collect();
    let dists_u8: Vec<u8> = dists_u32
        .iter()
        .map(|&d| if d == u32::MAX { u8::MAX } else { d as u8 })
        .collect();
    let dists_f64: Vec<f64> = dists_u32
        .iter()
        .map(|&d| {
            if d == u32::MAX {
                f64::INFINITY
            } else {
                f64::from(d)
            }
        })
        .collect();

    let cfg = OrtmannSparseStressConfig::new()
        .with_iterations(6)
        .with_seed(9);

    let p_f64 =
        OrtmannSparseProblem::<f64>::from_pivots(&g_unweighted, &pivots, &dists_f64, cfg.clone())
            .unwrap();
    let s_ref = SgdSolver::<Layout2d<f64>>::ortmann_sparse_stress_from_problem(&p_f64, cfg.clone())
        .unwrap();
    let s_dir_f64 = SgdSolver::<Layout2d<f64>>::ortmann_sparse_stress_from_pivots(
        &g_unweighted,
        &pivots,
        &dists_f64,
        cfg.clone(),
    )
    .unwrap();
    let s_dir_u32 = SgdSolver::<Layout2d<f64>>::ortmann_sparse_stress_from_pivots_u32(
        &g_unweighted,
        &pivots,
        &dists_u32,
        cfg.clone(),
    )
    .unwrap();
    let s_dir_u16 = SgdSolver::<Layout2d<f64>>::ortmann_sparse_stress_from_pivots_u16(
        &g_unweighted,
        &pivots,
        &dists_u16,
        cfg.clone(),
    )
    .unwrap();
    let s_dir_u8 = SgdSolver::<Layout2d<f64>>::ortmann_sparse_stress_from_pivots_u8(
        &g_unweighted,
        &pivots,
        &dists_u8,
        cfg.clone(),
    )
    .unwrap();

    assert_solvers_bit_exact(&s_ref, &s_dir_f64, n);
    assert_solvers_bit_exact(&s_ref, &s_dir_u32, n);
    assert_solvers_bit_exact(&s_ref, &s_dir_u16, n);
    assert_solvers_bit_exact(&s_ref, &s_dir_u8, n);

    // f32 scalar parity for u8/u32
    let p_u8_32 =
        OrtmannSparseProblem::<f32>::from_pivots_u8(&g_unweighted, &pivots, &dists_u8, cfg.clone())
            .unwrap();
    let s_ref32 =
        SgdSolver::<Layout2d<f32>>::ortmann_sparse_stress_from_problem(&p_u8_32, cfg.clone())
            .unwrap();
    let s_dir32 = SgdSolver::<Layout2d<f32>>::ortmann_sparse_stress_from_pivots_u8(
        &g_unweighted,
        &pivots,
        &dists_u8,
        cfg,
    )
    .unwrap();
    assert_solvers_bit_exact(&s_ref32, &s_dir32, n);
}
