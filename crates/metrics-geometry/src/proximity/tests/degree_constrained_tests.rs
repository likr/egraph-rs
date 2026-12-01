use std::collections::BTreeSet;

use egraph_core::{
    CoreError, CoreResult, DeterministicRng, Graph, Layout2d, Layout3d, LayoutNd, LayoutStorage,
    ManifoldKind, ManifoldLayout2d, MetricSpace,
};
use egraph_spatial_trees::StaticKdTree;

use crate::build_undirected_adjacency;
use crate::spatial_index::{build_spatial_index, dist_sq_f64};

use super::super::*;
use super::degree_shape_tests::{brute_dgg_edges_2d, brute_drng_edges_2d};

fn simple_degrees<W>(graph: &Graph<W>) -> Vec<usize> {
    build_undirected_adjacency(graph)
        .into_iter()
        .map(|nbrs| nbrs.len())
        .collect()
}

fn brute_constrain_2d<W>(
    graph: &Graph<W>,
    layout: &Layout2d<f64>,
    candidates: Vec<(u32, u32)>,
) -> Vec<(u32, u32)> {
    let deg = simple_degrees(graph);
    let mut keyed: Vec<(f64, u32, u32)> = Vec::with_capacity(candidates.len());
    let mut overflow_or_underflow = false;
    for (u, v) in candidates {
        let dx = layout.x()[u as usize] - layout.x()[v as usize];
        let dy = layout.y()[u as usize] - layout.y()[v as usize];
        let d_sq = dx * dx + dy * dy;
        if !d_sq.is_finite() || d_sq <= 0.0 {
            overflow_or_underflow = true;
        }
        keyed.push((d_sq, u, v));
    }
    if overflow_or_underflow {
        for (key, u, v) in &mut keyed {
            *key = layout.distance(*u as usize, *v as usize);
        }
    }
    keyed.sort_unstable_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let mut cap = deg;
    let mut out = Vec::new();
    for (_, u, v) in keyed {
        if cap[u as usize] > 0 && cap[v as usize] > 0 {
            cap[u as usize] -= 1;
            cap[v as usize] -= 1;
            out.push((u, v));
        }
    }
    out.sort_unstable();
    out
}

fn assert_capacity_invariant<W>(graph: &Graph<W>, edges: &[(u32, u32)]) {
    let deg = simple_degrees(graph);
    let mut used = vec![0usize; graph.num_nodes()];
    for &(u, v) in edges {
        assert!(u < v);
        used[u as usize] += 1;
        used[v as usize] += 1;
    }
    for (v, (&u_cnt, &d_cnt)) in used.iter().zip(deg.iter()).enumerate() {
        assert!(
            u_cnt <= d_cnt,
            "capacity violated at vertex {v}: deg_S={u_cnt} > deg_G={d_cnt}"
        );
    }
}

struct CustomMetricCloud {
    pts: Vec<[f64; 3]>,
}

impl LayoutStorage for CustomMetricCloud {
    type Scalar = f64;

    fn len(&self) -> usize {
        self.pts.len()
    }

    fn validate_finite(&self) -> CoreResult<()> {
        Ok(())
    }
}

impl MetricSpace for CustomMetricCloud {
    fn distance(&self, i: usize, j: usize) -> f64 {
        let a = self.pts[i];
        let b = self.pts[j];
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let dz = a[2] - b[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    }
}

#[test]
fn test_degree_constrained_2d_oracle_capacity_and_inclusions() {
    for seed in 1..=8u64 {
        let mut rng = DeterministicRng::from_seed_u64(2000 + seed);
        let n = 45usize;
        let xs: Vec<f64> = (0..n).map(|_| (rng.next_f64() - 0.5) * 10.0).collect();
        let ys: Vec<f64> = (0..n).map(|_| (rng.next_f64() - 0.5) * 10.0).collect();
        let layout = Layout2d::from_xy(xs, ys).unwrap();
        let tree = build_spatial_index(&layout).unwrap();

        let mut g_edges = Vec::new();
        for u in 0..n as u32 {
            for v in (u + 1)..n as u32 {
                if (u * 3 + v * 5 + seed as u32).is_multiple_of(11) {
                    g_edges.push((u, v));
                }
            }
        }
        let g = Graph::<f64>::from_edges(n, &g_edges, None, false, false).unwrap();

        let dgg = brute_dgg_edges_2d(&g, &layout);
        let drng = brute_drng_edges_2d(&g, &layout);
        let oracle_dcgg = brute_constrain_2d(&g, &layout, dgg.clone());
        let oracle_dcrng = brute_constrain_2d(&g, &layout, drng.clone());
        let exp_q_dcgg = mean_jaccard_graph_vs_edges(&g, &oracle_dcgg);
        let exp_q_dcrng = mean_jaccard_graph_vs_edges(&g, &oracle_dcrng);

        assert_capacity_invariant(&g, &oracle_dcgg);
        assert_capacity_invariant(&g, &oracle_dcrng);

        let set_dgg: BTreeSet<_> = dgg.into_iter().collect();
        let set_drng: BTreeSet<_> = drng.into_iter().collect();
        assert!(oracle_dcgg.iter().all(|e| set_dgg.contains(e)));
        assert!(oracle_dcrng.iter().all(|e| set_drng.contains(e)));

        for num_sectors in [1usize, 4, 16, 32] {
            assert_eq!(
                degree_constrained_gabriel_graph_edges_with_sectors(&g, &layout, num_sectors)
                    .unwrap(),
                oracle_dcgg
            );
            assert_eq!(
                degree_constrained_gabriel_graph_edges_with_index_and_sectors(
                    &g,
                    &layout,
                    &tree,
                    num_sectors
                )
                .unwrap(),
                oracle_dcgg
            );
            assert_eq!(
                degree_constrained_relative_neighborhood_edges_with_sectors(
                    &g,
                    &layout,
                    num_sectors
                )
                .unwrap(),
                oracle_dcrng
            );
            assert_eq!(
                degree_constrained_relative_neighborhood_edges_with_index_and_sectors(
                    &g,
                    &layout,
                    &tree,
                    num_sectors
                )
                .unwrap(),
                oracle_dcrng
            );
            assert_eq!(
                degree_constrained_gabriel_graph_preservation_with_sectors(
                    &g,
                    &layout,
                    num_sectors
                )
                .unwrap()
                .to_bits(),
                exp_q_dcgg.to_bits()
            );
            assert_eq!(
                degree_constrained_gabriel_graph_preservation_with_index_and_sectors(
                    &g,
                    &layout,
                    &tree,
                    num_sectors
                )
                .unwrap()
                .to_bits(),
                exp_q_dcgg.to_bits()
            );
            assert_eq!(
                degree_constrained_relative_neighborhood_preservation_with_sectors(
                    &g,
                    &layout,
                    num_sectors
                )
                .unwrap()
                .to_bits(),
                exp_q_dcrng.to_bits()
            );
            assert_eq!(
                degree_constrained_relative_neighborhood_preservation_with_index_and_sectors(
                    &g,
                    &layout,
                    &tree,
                    num_sectors
                )
                .unwrap()
                .to_bits(),
                exp_q_dcrng.to_bits()
            );
        }
    }

    // Verify E_dcRNG <= E_dcGG on a clean 4-path layout where geometric hierarchy aligns.
    let g_path =
        Graph::<f64>::from_edges(4, &[(0, 1), (1, 2), (2, 3)], None, false, false).unwrap();
    let l_path = Layout2d::from_xy(vec![0.0, 1.0, 2.1, 3.3], vec![0.0, 0.1, -0.1, 0.0]).unwrap();
    let dc_rng = degree_constrained_relative_neighborhood_edges(&g_path, &l_path).unwrap();
    let dc_gg = degree_constrained_gabriel_graph_edges(&g_path, &l_path).unwrap();
    let set_dc_gg: BTreeSet<_> = dc_gg.into_iter().collect();
    assert!(dc_rng.iter().all(|e| set_dc_gg.contains(e)));
}

#[test]
fn test_degree_constrained_canonical_ordering_ties_and_extreme_overflow() {
    // 1. Canonical ordering selects strictly shortest edges first and breaks ties by (u, v).
    // Path 0 - 1 - 2 with deg = [1, 1, 1] -> Wait: if g = [(0, 1), (2, 3)]?
    // Let g be 1-edge + star: vertex 1 has deg = 1, vertices 0, 2, 3 have deg = 1? No,
    // let g = [(0, 1), (1, 2), (2, 3)] => deg = [1, 2, 2, 1]. Or simpler:
    // Collinear/spaced layout where vertex 0 (deg=1) sees 1 at dist 5, 2 at dist 2, 3 at dist 2:
    // Use isolated graph pairs so deg = [1, 1, 1, 1]: g = [(0, 3), (1, 2)].
    // Layout: 0 at (0,0), 1 at (2,0), 2 at (2,0)? No, distinct points:
    // 0 at (0,0), 1 at (10,0), 2 at (0, 3), 3 at (0, 1).
    // Shortest edge from 0 is (0, 3) at dist 1.0! And (0, 2) is blocked by 3, (1, 3) is dist sqrt(101), etc.
    // To test tie breaking: regular square side=1, g = [(0, 2), (1, 3)] => deg = [1, 1, 1, 1].
    // All 4 perimeter edges have dist^2 = 1.0 (exact tie!).
    // Sorted by (1.0, u, v): (0, 1), (0, 3), (1, 2), (2, 3).
    // Greedy admits (0, 1) [cap 0=0, 1=0], skips (0, 3), skips (1, 2), admits (2, 3)!
    let g_tie = Graph::<f64>::from_edges(4, &[(0, 2), (1, 3)], None, false, false).unwrap();
    let l_tie = Layout2d::from_xy(vec![0.0, 1.0, 1.0, 0.0], vec![0.0, 0.0, 1.0, 1.0]).unwrap();
    assert_eq!(
        degree_constrained_gabriel_graph_edges(&g_tie, &l_tie).unwrap(),
        vec![(0, 1), (2, 3)]
    );
    assert_eq!(
        degree_constrained_relative_neighborhood_edges(&g_tie, &l_tie).unwrap(),
        vec![(0, 1), (2, 3)]
    );

    // 2. Overflow-safe sorting at |coord| > 1e154 (e.g. 1e160) with mixed normal + huge edges!
    // Graph: (0, 1) and (2, 3) and (2, 4) -> wait: let vertex 2 have deg=1 (say edge (2, 3)),
    // 0 have deg=1 (edge (0, 1)), 4 have deg=1 (edge (4, 5)), 5 have deg=1, and let
    // vertices 2 at (0, 0), 3 at (3e160, 0), 4 at (1e160, 0), plus normal pair (0, 1) at ((0,1), (0,2))!
    // Actually on line: 0=(0,0), 1=(0,1), 2=(1e160,0), 3=(3e160,0), 4=(6e160,0), 5=(10e160,0).
    // d(2,3) = 2e160, d(3,4) = 3e160, d(4,5) = 4e160 (all dist_sq overflow to +inf!).
    // Give 2,3,4,5 degree 1 each via edges (2,5), (3,4) -> deg = [1,1,1,1,1,1] with g = [(0,1),(2,5),(3,4)].
    // Candidate dGG/dRNG edges along x-axis between {2,3,4,5}: (2,3) len 2e160, (3,4) len 3e160, (4,5) len 4e160.
    // Because dist_sq overflows to +inf for (2,3), (3,4), (4,5), fallback MUST use `hypot` (`layout.distance`),
    // admitting (2,3) [2e160] and (4,5) [4e160] (NOT (3,4), which would happen if tie-broken on `inf` when ordered differently,
    // wait: test reverse index order too: put 2 at 10e160, 3 at 6e160, 4 at 3e160, 5 at 1e160!).
    // In reverse coordinate order: 2=(10e160,0), 3=(6e160,0), 4=(3e160,0), 5=(1e160,0)!
    // Without overflow-safe `layout.distance`, `dist_sq` for (2,3), (3,4), (4,5) would ALL be `+inf`,
    // tie-breaking by (u,v) would admit (2,3) [len 4e160] and (4,5) [len 2e160];
    // NOW put 2=(10e160,0), 3=(7e160,0), 4=(2e160,0), 5=(1e160,0) with deg=[1,1,1,1,1,1]:
    // Wait: (3,4) has len 5e160, (2,3) has len 3e160, (4,5) has len 1e160.
    // Even sharper: put 2=(10e160,0), 3=(5e160,0), 4=(3e160,0), 5=(0,0) -> NO, we want the SHORTEST edge
    // to have LARGER node indices (e.g. (3,4) shortest = 1e160, (2,3) = 4e160, (4,5) = 5e160)!
    // Let: 0=(0,0), 1=(0,1) [finite dist_sq=1.0!], 2=(10e160,0), 3=(6e160,0), 4=(5e160,0), 5=(0.5e160,0) -> wait:
    // Let's check pairwise distances:
    //   2 at 10e160, 3 at 6e160, 4 at 5e160, 5 at 0.5e160:
    //   (2,3) = 4e160, (3,4) = 1e160 (SHORTEST among {2,3,4,5}!), (4,5) = 4.5e160!
    // If `dist_sq` overflowed to `inf` without `hypot` fallback, `(2,3)` would beat `(3,4)` on `(u,v)` tie-break,
    // giving `[(0,1), (2,3), (4,5)]`!
    // With overflow-safe `layout.distance` fallback, `(3,4)` [1e160] MUST win over `(2,3)` [4e160],
    // giving `[(0,1), (3,4)]` (since deg[2]=1 and deg[5]=1 cannot connect directly across 3,4 in dGG/dRNG)!
    let g_ovf = Graph::<f64>::from_edges(6, &[(0, 1), (2, 5), (3, 4)], None, false, false).unwrap();
    let l_ovf = Layout2d::from_xy(
        vec![0.0, 0.0, 10e160, 6e160, 5e160, 0.5e160],
        vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    )
    .unwrap();
    let t_ovf = build_spatial_index(&l_ovf).unwrap();
    let dgg_ovf = degree_gabriel_graph_edges(&g_ovf, &l_ovf).unwrap();
    assert!(
        dgg_ovf.contains(&(0, 1)),
        "expected (0, 1) in dgg_ovf, got {dgg_ovf:?}"
    );
    let exp_ovf = vec![(0, 1), (3, 4)];
    assert_eq!(
        degree_constrained_gabriel_graph_edges(&g_ovf, &l_ovf).unwrap(),
        exp_ovf
    );
    assert_eq!(
        degree_constrained_gabriel_graph_edges_with_index(&g_ovf, &l_ovf, &t_ovf).unwrap(),
        exp_ovf
    );
    assert_eq!(
        degree_constrained_relative_neighborhood_edges(&g_ovf, &l_ovf).unwrap(),
        exp_ovf
    );
    assert_eq!(
        degree_constrained_relative_neighborhood_edges_with_index(&g_ovf, &l_ovf, &t_ovf).unwrap(),
        exp_ovf
    );
    assert_eq!(
        degree_constrained_gabriel_graph_edges_with_sectors(&g_ovf, &l_ovf, 1).unwrap(),
        exp_ovf
    );

    // 3. Also test underflow-safe sorting at |coord| < 1e-165 (e.g. 1e-170).
    let l_unf = Layout2d::from_xy(
        vec![0.0, 0.0, 10e-170, 6e-170, 5e-170, 0.5e-170],
        vec![0.0, 0.1e-170, 0.0, 0.0, 0.0, 0.0],
    )
    .unwrap();
    let t_unf = build_spatial_index(&l_unf).unwrap();
    assert_eq!(
        degree_constrained_gabriel_graph_edges(&g_ovf, &l_unf).unwrap(),
        exp_ovf
    );
    assert_eq!(
        degree_constrained_gabriel_graph_edges_with_index(&g_ovf, &l_unf, &t_unf).unwrap(),
        exp_ovf
    );
}

#[test]
fn test_degree_constrained_nd_3d_f32_manifold_and_errors() {
    let g6 = Graph::<f64>::from_edges(
        6,
        &[(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 3)],
        None,
        false,
        false,
    )
    .unwrap();
    let l3 = Layout3d::from_xyz(
        vec![0.0, 1.2, 0.4, 2.1, -0.5, 1.8],
        vec![0.0, 0.3, 1.6, 0.8, 1.1, -0.7],
        vec![0.0, 0.9, -0.4, 1.3, 0.5, 0.2],
    )
    .unwrap();
    let t3 = build_spatial_index(&l3).unwrap();
    let mut flat3 = Vec::with_capacity(18);
    let mut pts3 = Vec::with_capacity(6);
    for i in 0..6 {
        flat3.extend_from_slice(&[l3.x()[i], l3.y()[i], l3.z()[i]]);
        pts3.push([l3.x()[i], l3.y()[i], l3.z()[i]]);
    }
    let lnd3 = LayoutNd::from_flat(6, 3, &flat3).unwrap();
    let cust = CustomMetricCloud { pts: pts3 };

    let dcgg_l3 = degree_constrained_gabriel_graph_edges(&g6, &l3).unwrap();
    assert_eq!(
        degree_constrained_gabriel_graph_edges_with_index(&g6, &l3, &t3).unwrap(),
        dcgg_l3
    );
    assert_eq!(
        degree_constrained_gabriel_graph_edges(&g6, &lnd3).unwrap(),
        dcgg_l3
    );
    assert_eq!(
        degree_constrained_gabriel_graph_edges(&g6, &cust).unwrap(),
        dcgg_l3
    );
    assert_capacity_invariant(&g6, &dcgg_l3);

    let dcrng_l3 = degree_constrained_relative_neighborhood_edges(&g6, &l3).unwrap();
    assert_eq!(
        degree_constrained_relative_neighborhood_edges(&g6, &lnd3).unwrap(),
        dcrng_l3
    );
    assert_eq!(
        degree_constrained_relative_neighborhood_edges(&g6, &cust).unwrap(),
        dcrng_l3
    );
    assert_capacity_invariant(&g6, &dcrng_l3);

    // f32 & ManifoldLayout2d
    let l2_32 = Layout2d::from_xy(
        vec![0.0_f32, 1.0, 0.5, 2.0, 3.0, 2.5],
        vec![0.0_f32, 0.0, 0.8, 1.0, 1.0, 1.8],
    )
    .unwrap();
    assert!(
        (0.0..=1.0).contains(&degree_constrained_gabriel_graph_preservation(&g6, &l2_32).unwrap())
    );
    assert!(
        (0.0..=1.0)
            .contains(&degree_constrained_relative_neighborhood_preservation(&g6, &l2_32).unwrap())
    );

    for kind in [
        ManifoldKind::HyperbolicPoincare,
        ManifoldKind::HyperbolicLorentz,
        ManifoldKind::Spherical,
        ManifoldKind::Torus2d,
    ] {
        let ml = ManifoldLayout2d::<f64>::init(kind, 6, 55, 0.5).unwrap();
        let e_dcgg = degree_constrained_gabriel_graph_edges(&g6, &ml).unwrap();
        let e_dcrng = degree_constrained_relative_neighborhood_edges(&g6, &ml).unwrap();
        assert_capacity_invariant(&g6, &e_dcgg);
        assert_capacity_invariant(&g6, &e_dcrng);
        assert!(
            (0.0..=1.0).contains(&degree_constrained_gabriel_graph_preservation(&g6, &ml).unwrap())
        );
        assert!(
            (0.0..=1.0).contains(
                &degree_constrained_relative_neighborhood_preservation(&g6, &ml).unwrap()
            )
        );
    }

    // N = 0, N = 1, NaN, mismatch, num_sectors == 0
    let g0 = Graph::<f64>::from_edges(0, &[], None, false, false).unwrap();
    let l0 = Layout2d::<f64>::zeros(0);
    assert_eq!(
        degree_constrained_gabriel_graph_preservation(&g0, &l0).unwrap(),
        0.0
    );
    assert_eq!(
        degree_constrained_relative_neighborhood_preservation(&g0, &l0).unwrap(),
        0.0
    );
    assert!(matches!(
        degree_constrained_gabriel_graph_edges_with_sectors(&g0, &l0, 0),
        Err(CoreError::InvalidInput(_))
    ));

    let g1 = Graph::<f64>::from_edges(1, &[], None, false, false).unwrap();
    let l1 = Layout2d::from_xy(vec![0.0], vec![0.0]).unwrap();
    assert_eq!(
        degree_constrained_gabriel_graph_preservation(&g1, &l1).unwrap(),
        1.0
    );
    assert_eq!(
        degree_constrained_relative_neighborhood_preservation(&g1, &l1).unwrap(),
        1.0
    );

    let l_nan = Layout2d::from_xy(vec![f64::NAN], vec![0.0]).unwrap();
    assert!(matches!(
        degree_constrained_gabriel_graph_edges(&g1, &l_nan),
        Err(CoreError::NonFiniteValue { .. })
    ));
    let l2 = Layout2d::<f64>::zeros(2);
    let t2 = StaticKdTree::<2, f64>::from_layout(&l2).unwrap();
    assert!(matches!(
        degree_constrained_relative_neighborhood_edges_with_index(&g1, &l1, &t2),
        Err(CoreError::DimensionMismatch { .. })
    ));

    // Confirm dist_sq_f64 import is exercised cleanly in oracle parity test.
    assert!(dist_sq_f64(&[0.0, 0.0], &[3.0, 4.0]) == 25.0);
}
