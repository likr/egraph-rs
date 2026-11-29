use egraph_core::{CoreError, CsrGraph, Layout2d, LayoutGenerator};
use egraph_linalg::{BfsWorkspace, select_maxmin_sp_pivots};

use super::{PivotMds, PivotMdsReport};

fn make_grid_unit(rows: usize, cols: usize) -> CsrGraph<()> {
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
    CsrGraph::<()>::from_unweighted_edges(n, &edges, false, false).unwrap()
}

fn make_hypercube_unit(dims: usize) -> CsrGraph<()> {
    let n = 1usize << dims;
    let mut edges = Vec::new();
    for u in 0..n {
        for b in 0..dims {
            let v = u ^ (1 << b);
            if u < v {
                edges.push((u as u32, v as u32));
            }
        }
    }
    CsrGraph::<()>::from_unweighted_edges(n, &edges, false, false).unwrap()
}

#[test]
fn test_pivot_mds_from_pivot_distances_u32_u16_u8_match_f64_and_graph() {
    // 20x16 = 320 nodes (> PIVOT_TILE_V = 256 so multi-tile L1 streaming is exercised).
    let g = make_grid_unit(20, 16);
    let n = g.num_nodes();
    let pivots = select_maxmin_sp_pivots(&g, 16, 42, 2).unwrap();
    let h = pivots.len();

    let mut bfs = BfsWorkspace::new(n);
    let mut dists_u32 = vec![u32::MAX; h * n];
    for (k, &p) in pivots.iter().enumerate() {
        bfs.bfs_from_u32(&g, p as usize, &mut dists_u32[k * n..(k + 1) * n])
            .unwrap();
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

    let (lay_graph, rep_graph) = PivotMds::<Layout2d<f64>, ()>::new(&g)
        .with_pivots(&pivots)
        .generate_with_report()
        .unwrap();
    let (lay_f64, rep_f64) = PivotMds::<Layout2d<f64>>::from_pivot_distances(&dists_f64, n, h)
        .generate_with_report()
        .unwrap();
    let (lay_u32, rep_u32) = PivotMds::<Layout2d<f64>>::from_pivot_distances_u32(&dists_u32, n, h)
        .generate_with_report()
        .unwrap();
    let (lay_u16, rep_u16) = PivotMds::<Layout2d<f64>>::from_pivot_distances_u16(&dists_u16, n, h)
        .generate_with_report()
        .unwrap();
    let (lay_u8, rep_u8) = PivotMds::<Layout2d<f64>>::from_pivot_distances_u8(&dists_u8, n, h)
        .generate_with_report()
        .unwrap();

    // u32, u16, u8, and f64 pivot-major paths must be bit-identical.
    assert_eq!(lay_f64, lay_u32);
    assert_eq!(lay_f64, lay_u16);
    assert_eq!(lay_f64, lay_u8);
    assert_eq!(rep_f64, rep_u32);
    assert_eq!(rep_f64, rep_u16);
    assert_eq!(rep_f64, rep_u8);

    // Graph::with_pivots now streams pivot-major distances directly and must be bit-identical
    // to from_pivot_distances_u32.
    assert_eq!(lay_graph, lay_u32);
    assert_eq!(rep_graph, rep_u32);

    // generate_into_with_report writes identical layout & report.
    let mut into_lay = Layout2d::<f64>::zeros(n);
    let rep_into = PivotMds::<Layout2d<f64>>::from_pivot_distances_u32(&dists_u32, n, h)
        .generate_into_with_report(&mut into_lay)
        .unwrap();
    assert_eq!(into_lay, lay_u32);
    assert_eq!(rep_into, rep_u32);
}

#[test]
fn test_pivot_mds_generate_into_overwrites_stale_coords_on_trivial_and_low_rank_inputs() {
    let g1 = CsrGraph::<()>::from_unweighted_edges(1, &[], false, false).unwrap();
    for target_std in [Some(1.0), None] {
        let mut lay_graph = Layout2d::<f64>::from_xy(vec![99.0], vec![-42.0]).unwrap();
        let rep_graph = PivotMds::<Layout2d<f64>, ()>::new(&g1)
            .with_target_std(target_std)
            .generate_into_with_report(&mut lay_graph)
            .unwrap();
        let mut lay_u32 = Layout2d::<f64>::from_xy(vec![99.0], vec![-42.0]).unwrap();
        let rep_u32 = PivotMds::<Layout2d<f64>>::from_pivot_distances_u32(&[0, 0], 1, 2)
            .with_target_std(target_std)
            .generate_into_with_report(&mut lay_u32)
            .unwrap();
        let mut lay_f64 = Layout2d::<f64>::from_xy(vec![99.0], vec![-42.0]).unwrap();
        let rep_f64 = PivotMds::<Layout2d<f64>>::from_pivot_distances(&[0.0, 0.0], 1, 2)
            .with_target_std(target_std)
            .generate_into_with_report(&mut lay_f64)
            .unwrap();
        assert_eq!(lay_graph.x(), &[0.0]);
        assert_eq!(lay_graph.y(), &[0.0]);
        assert_eq!(lay_graph, lay_u32);
        assert_eq!(lay_graph, lay_f64);
        assert_eq!(rep_graph, rep_u32);
        assert_eq!(rep_graph, rep_f64);
    }

    // Low-rank (k = 1 < dims = 2): generate_into_with_report must overwrite stale y-coordinates
    // with 0.0 rather than preserving garbage, matching generate_with_report bit-for-bit.
    let mut dirty = Layout2d::<f64>::from_xy(vec![7.0, 8.0, 9.0], vec![77.0, 88.0, 99.0]).unwrap();
    let (fresh, rep_fresh) = PivotMds::<Layout2d<f64>>::from_pivot_distances_u32(&[0, 1, 2], 3, 1)
        .with_target_std(None)
        .generate_with_report()
        .unwrap();
    let rep_dirty = PivotMds::<Layout2d<f64>>::from_pivot_distances_u32(&[0, 1, 2], 3, 1)
        .with_target_std(None)
        .generate_into_with_report(&mut dirty)
        .unwrap();
    assert_eq!(dirty, fresh);
    assert_eq!(rep_dirty, rep_fresh);
    assert_eq!(dirty.y(), &[0.0, 0.0, 0.0]);

    // Graph with k = 1 explicit pivot also matches generate_with_report bit-for-bit.
    let g3 = CsrGraph::<()>::from_unweighted_edges(3, &[(0, 1), (1, 2)], false, false).unwrap();
    let mut dirty_g = Layout2d::<f64>::from_xy(vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]).unwrap();
    let (fresh_g, rep_fg) = PivotMds::<Layout2d<f64>, ()>::new(&g3)
        .with_pivots(&[0])
        .generate_with_report()
        .unwrap();
    let rep_dg = PivotMds::<Layout2d<f64>, ()>::new(&g3)
        .with_pivots(&[0])
        .generate_into_with_report(&mut dirty_g)
        .unwrap();
    assert_eq!(dirty_g, fresh_g);
    assert_eq!(rep_dg, rep_fg);
}

#[test]
fn test_pivot_mds_embeddability_2d_distinguishes_planar_grid_from_hypercube() {
    let grid = make_grid_unit(12, 12);
    let (_, rep_grid) = PivotMds::<Layout2d<f64>, ()>::new(&grid)
        .with_num_pivots(24)
        .with_seed(42)
        .generate_with_report()
        .unwrap();
    assert!(
        rep_grid.embeddability_2d > 0.85,
        "2D grid should have high rho_2d, got {}",
        rep_grid.embeddability_2d
    );
    assert!(
        rep_grid.eigenvalues.windows(2).all(|w| w[0] >= w[1]),
        "eigenvalues must be sorted descending"
    );
    assert_eq!(rep_grid.explained_variance_ratio(0), 0.0);
    assert!((rep_grid.explained_variance_ratio(2) - rep_grid.embeddability_2d).abs() < 1e-12);
    assert!((rep_grid.explained_variance_ratio(rep_grid.eigenvalues.len()) - 1.0).abs() < 1e-12);

    // 6D hypercube (64 vertices) has genuinely high intrinsic dimensionality.
    let cube = make_hypercube_unit(6);
    let (_, rep_cube) = PivotMds::<Layout2d<f64>, ()>::new(&cube)
        .with_num_pivots(32)
        .with_seed(42)
        .generate_with_report()
        .unwrap();
    assert!(
        rep_cube.embeddability_2d < 0.55,
        "6D hypercube should have much lower rho_2d than 2D grid, got {}",
        rep_cube.embeddability_2d
    );
    assert!(rep_cube.embeddability_2d < rep_grid.embeddability_2d);
}

#[test]
fn test_pivot_mds_u32_disconnected_and_fail_fast_validation() {
    // Disconnected graph: two 4-cycles, unreachable encoded as u32::MAX.
    let g = CsrGraph::<()>::from_unweighted_edges(
        8,
        &[
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
        ],
        false,
        false,
    )
    .unwrap();
    let pivots = [0u32, 2, 4, 6];
    let mut bfs = BfsWorkspace::new(8);
    let mut d_u32 = vec![u32::MAX; 32];
    let mut d_f64 = vec![f64::INFINITY; 32];
    for (k, &p) in pivots.iter().enumerate() {
        bfs.bfs_from_u32(&g, p as usize, &mut d_u32[k * 8..(k + 1) * 8])
            .unwrap();
        bfs.bfs_from(&g, p as usize, &mut d_f64[k * 8..(k + 1) * 8])
            .unwrap();
    }
    let l_u32: Layout2d<f64> = PivotMds::from_pivot_distances_u32(&d_u32, 8, 4)
        .generate()
        .unwrap();
    let l_f64: Layout2d<f64> = PivotMds::from_pivot_distances(&d_f64, 8, 4)
        .generate()
        .unwrap();
    assert_eq!(l_u32, l_f64);

    // Singleton & empty return trivial embeddability_2d == 1.0.
    let (_, rep0): (Layout2d<f64>, PivotMdsReport) = PivotMds::from_pivot_distances_u32(&[], 0, 2)
        .generate_with_report()
        .unwrap();
    assert_eq!(rep0.embeddability_2d, 1.0);
    let (_, rep1): (Layout2d<f64>, PivotMdsReport) =
        PivotMds::from_pivot_distances_u32(&[0, 0], 1, 2)
            .generate_with_report()
            .unwrap();
    assert_eq!(rep1.embeddability_2d, 1.0);

    // Validation errors fail fast.
    assert!(matches!(
        PivotMds::<Layout2d<f64>>::from_pivot_distances_u32(&d_u32[..10], 8, 4).generate(),
        Err(CoreError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        PivotMds::<Layout2d<f64>>::from_pivot_distances_u32(&[], 8, 0).generate(),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        PivotMds::<Layout2d<f64>>::from_pivot_distances_u32(&d_u32, 8, 4)
            .with_pivots(&pivots)
            .generate(),
        Err(CoreError::InvalidInput(_))
    ));
    let mut wrong_len = Layout2d::<f64>::zeros(5);
    assert!(matches!(
        PivotMds::<Layout2d<f64>>::from_pivot_distances_u32(&d_u32, 8, 4)
            .generate_into_with_report(&mut wrong_len),
        Err(CoreError::DimensionMismatch { .. })
    ));
}
