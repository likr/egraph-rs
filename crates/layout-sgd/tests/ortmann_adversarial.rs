use egraph_core::{CsrGraph, IterativeSolver, Layout2d};
use egraph_layout_sgd::{OrtmannSparseProblem, OrtmannSparseStressConfig, SgdSolver};
use egraph_linalg::BfsWorkspace;

#[test]
fn ortmann_hop_distances_f32_scalar_u16_sentinel_directed_self_loops_and_u32_overflow_boundary() {
    // 1. f32 scalar path matches across f64/u32/u16/u8 inputs including u16::MAX disconnected.
    let g_disc =
        CsrGraph::<()>::from_unweighted_edges(6, &[(0, 1), (1, 2), (3, 4), (4, 5)], false, false)
            .unwrap();
    let pivots = [0u32, 3u32];
    let mut bfs = BfsWorkspace::new(6);
    let mut d_u32 = vec![u32::MAX; 12];
    for (k, &p) in pivots.iter().enumerate() {
        bfs.bfs_from_u32(&g_disc, p as usize, &mut d_u32[k * 6..(k + 1) * 6])
            .unwrap();
    }
    let d_u16: Vec<u16> = d_u32
        .iter()
        .map(|&d| if d == u32::MAX { u16::MAX } else { d as u16 })
        .collect();
    let d_u8: Vec<u8> = d_u32
        .iter()
        .map(|&d| if d == u32::MAX { u8::MAX } else { d as u8 })
        .collect();
    let d_f64: Vec<f64> = d_u32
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
        .with_iterations(8)
        .with_seed(11);
    let pf32_f64 =
        OrtmannSparseProblem::<f32>::from_pivots(&g_disc, &pivots, &d_f64, cfg.clone()).unwrap();
    let pf32_u32 =
        OrtmannSparseProblem::<f32>::from_pivots_u32(&g_disc, &pivots, &d_u32, cfg.clone())
            .unwrap();
    let pf32_u16 =
        OrtmannSparseProblem::<f32>::from_pivots_u16(&g_disc, &pivots, &d_u16, cfg.clone())
            .unwrap();
    let pf32_u8 =
        OrtmannSparseProblem::<f32>::from_pivots_u8(&g_disc, &pivots, &d_u8, cfg.clone()).unwrap();
    assert_eq!(pf32_f64, pf32_u32);
    assert_eq!(pf32_f64, pf32_u16);
    assert_eq!(pf32_f64, pf32_u8);

    let mut s32_u16 = SgdSolver::<Layout2d<f32>>::ortmann_sparse_stress_from_pivots_u16(
        &g_disc,
        &pivots,
        &d_u16,
        cfg.clone(),
    )
    .unwrap();
    let mut s32_u8 = SgdSolver::<Layout2d<f32>>::ortmann_sparse_stress_from_pivots_u8(
        &g_disc,
        &pivots,
        &d_u8,
        cfg.clone(),
    )
    .unwrap();
    let mut l_u16 = Layout2d::<f32>::init(6, 5, 1.0).unwrap();
    let mut l_u8 = l_u16.clone();
    s32_u16.run(&mut l_u16).unwrap();
    s32_u8.run(&mut l_u8).unwrap();
    assert_eq!(l_u16, l_u8);
    assert!(l_u16.is_all_finite());

    // 2. Directed graph with self-loops matches between f64 and u32 builders.
    let g_dir = CsrGraph::<()>::from_unweighted_edges(
        5,
        &[(0, 0), (0, 1), (1, 2), (2, 3), (3, 4), (4, 4)],
        true,
        true,
    )
    .unwrap();
    let dir_u32 = [0u32, 1, 2, 3, 4, 4, 3, 2, 1, 0];
    let dir_f64: Vec<f64> = dir_u32.iter().map(|&d| f64::from(d)).collect();
    let pd_u32 =
        OrtmannSparseProblem::<f64>::from_pivots_u32(&g_dir, &[0, 4], &dir_u32, cfg.clone())
            .unwrap();
    let pd_f64 =
        OrtmannSparseProblem::<f64>::from_pivots(&g_dir, &[0, 4], &dir_f64, cfg.clone()).unwrap();
    assert_eq!(pd_u32, pd_f64);

    // 3. Asymmetric pivot distances (including one-way unreachable) match f64 oracle.
    let g_path =
        CsrGraph::<()>::from_unweighted_edges(4, &[(0, 1), (1, 2), (2, 3)], false, false).unwrap();
    let asym_u32 = [0u32, 1, 2, 3, u32::MAX, 2, 1, 0];
    let asym_f64: Vec<f64> = asym_u32
        .iter()
        .map(|&d| {
            if d == u32::MAX {
                f64::INFINITY
            } else {
                f64::from(d)
            }
        })
        .collect();
    let pa_u32 =
        OrtmannSparseProblem::<f64>::from_pivots_u32(&g_path, &[0, 3], &asym_u32, cfg.clone())
            .unwrap();
    let pa_f64 =
        OrtmannSparseProblem::<f64>::from_pivots(&g_path, &[0, 3], &asym_f64, cfg.clone()).unwrap();
    assert_eq!(pa_u32, pa_f64);
    assert!(
        !pa_u32
            .two_sided
            .iter()
            .any(|r| (r.u == 0 && r.v == 3) || (r.u == 3 && r.v == 0)),
        "one-way unreachable pivot pair (0, 3) must be skipped"
    );

    // 4. Huge u32 distances near 2^31 (where 2 * dpj overflows u32) must match exact f64 oracle.
    let huge_dpj = 2_147_483_648u32; // 2^31 -> 2 * huge_dpj = 2^32 > u32::MAX - 1
    let huge_d = u32::MAX - 1;
    let huge_u32 = [0u32, huge_dpj, huge_d, huge_d, huge_d, huge_d, 1000, 0];
    let huge_f64: Vec<f64> = huge_u32.iter().map(|&d| f64::from(d)).collect();
    let ph_u32 =
        OrtmannSparseProblem::<f64>::from_pivots_u32(&g_path, &[0, 3], &huge_u32, cfg.clone())
            .unwrap();
    let ph_f64 =
        OrtmannSparseProblem::<f64>::from_pivots(&g_path, &[0, 3], &huge_f64, cfg).unwrap();
    assert_eq!(ph_u32, ph_f64);
    // R(0) = {0 (0), 1 (2^31)}; for pair (0, 2) with d = 2^32 - 2, only dpj=0 satisfies 2*dpj <= d.
    let rec02 = ph_u32
        .one_sided
        .iter()
        .find(|r| r.u == 0 && r.v == 2)
        .expect("missing (0, 2) pair");
    let expected_w = 1.0 / (f64::from(huge_d) * f64::from(huge_d));
    assert!((rec02.w_vu - expected_w).abs() <= expected_w * 1e-12);
}
