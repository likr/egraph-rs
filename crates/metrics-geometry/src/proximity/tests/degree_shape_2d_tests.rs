use std::collections::BTreeSet;

use egraph_core::{DeterministicRng, Graph, Layout2d, Layout3d};

use crate::spatial_index::build_spatial_index;

use super::super::*;
use super::simple_degrees;

pub(super) fn brute_dgg_edges_2d<W>(graph: &Graph<W>, layout: &Layout2d<f64>) -> Vec<(u32, u32)> {
    let n = layout.len();
    let deg = simple_degrees(graph);
    let xs = layout.x();
    let ys = layout.y();
    let mut out = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let d_ij_sq = (xs[i] - xs[j]).powi(2) + (ys[i] - ys[j]).powi(2);
            if d_ij_sq <= 0.0 {
                continue;
            }
            let k_uv = deg[i].min(deg[j]);
            let mut witnesses = 0usize;
            for r in 0..n {
                if r == i || r == j {
                    continue;
                }
                let d_ir_sq = (xs[i] - xs[r]).powi(2) + (ys[i] - ys[r]).powi(2);
                let d_jr_sq = (xs[j] - xs[r]).powi(2) + (ys[j] - ys[r]).powi(2);
                if d_ir_sq + d_jr_sq <= d_ij_sq * (1.0 + 1e-12) {
                    witnesses += 1;
                    if witnesses > k_uv {
                        break;
                    }
                }
            }
            if witnesses <= k_uv {
                out.push((i as u32, j as u32));
            }
        }
    }
    out
}

pub(super) fn brute_drng_edges_2d<W>(graph: &Graph<W>, layout: &Layout2d<f64>) -> Vec<(u32, u32)> {
    let n = layout.len();
    let deg = simple_degrees(graph);
    let xs = layout.x();
    let ys = layout.y();
    let mut out = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let d_ij_sq = (xs[i] - xs[j]).powi(2) + (ys[i] - ys[j]).powi(2);
            if d_ij_sq <= 0.0 {
                continue;
            }
            let k_uv = deg[i].min(deg[j]);
            let thresh = d_ij_sq * (1.0 - 1e-12);
            let mut witnesses = 0usize;
            for r in 0..n {
                if r == i || r == j {
                    continue;
                }
                let d_ir_sq = (xs[i] - xs[r]).powi(2) + (ys[i] - ys[r]).powi(2);
                let d_jr_sq = (xs[j] - xs[r]).powi(2) + (ys[j] - ys[r]).powi(2);
                if d_ir_sq < thresh && d_jr_sq < thresh {
                    witnesses += 1;
                    if witnesses > k_uv {
                        break;
                    }
                }
            }
            if witnesses <= k_uv {
                out.push((i as u32, j as u32));
            }
        }
    }
    out
}

#[test]
fn test_degree_shape_2d_brute_oracle_sectors_and_inclusions() {
    for seed in 1..=8u64 {
        let mut rng = DeterministicRng::from_seed_u64(1000 + seed);
        let n = 48usize;
        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        for i in 0..n {
            if i < 36 {
                xs.push((rng.next_f64() - 0.5) * 4.0);
                ys.push((rng.next_f64() - 0.5) * 4.0);
            } else {
                xs.push((rng.next_f64() - 0.5) * 160.0);
                ys.push((rng.next_f64() - 0.5) * 160.0);
            }
        }
        let layout = Layout2d::from_xy(xs, ys).unwrap();
        let tree = build_spatial_index(&layout).unwrap();

        let mut g_edges = Vec::new();
        for u in 0..n as u32 {
            for v in (u + 1)..n as u32 {
                if (u + v + seed as u32).is_multiple_of(7) || v == u + 1 {
                    g_edges.push((u, v));
                }
            }
        }
        let g = Graph::<f64>::from_edges(n, &g_edges, None, false, false).unwrap();

        let oracle_dgg = brute_dgg_edges_2d(&g, &layout);
        let oracle_drng = brute_drng_edges_2d(&g, &layout);
        let exp_q_dgg = mean_jaccard_graph_vs_edges(&g, &oracle_dgg);
        let exp_q_drng = mean_jaccard_graph_vs_edges(&g, &oracle_drng);

        // Verify subset invariants: dRNG <= dGG and S_GG <= dGG and S_RNG <= dRNG.
        let set_dgg: BTreeSet<(u32, u32)> = oracle_dgg.iter().copied().collect();
        let set_drng: BTreeSet<(u32, u32)> = oracle_drng.iter().copied().collect();
        assert!(set_drng.is_subset(&set_dgg));
        for e in gabriel_graph_edges(&layout).unwrap() {
            assert!(set_dgg.contains(&e));
        }
        for e in relative_neighborhood_edges(&layout).unwrap() {
            assert!(set_drng.contains(&e));
        }

        for num_sectors in [1usize, 2, 4, 16, 32] {
            assert_eq!(
                degree_gabriel_graph_edges_with_sectors(&g, &layout, num_sectors).unwrap(),
                oracle_dgg
            );
            assert_eq!(
                degree_gabriel_graph_edges_with_index_and_sectors(&g, &layout, &tree, num_sectors)
                    .unwrap(),
                oracle_dgg
            );
            assert_eq!(
                degree_relative_neighborhood_edges_with_sectors(&g, &layout, num_sectors).unwrap(),
                oracle_drng
            );
            assert_eq!(
                degree_relative_neighborhood_edges_with_index_and_sectors(
                    &g,
                    &layout,
                    &tree,
                    num_sectors
                )
                .unwrap(),
                oracle_drng
            );
            assert_eq!(
                degree_gabriel_graph_preservation_with_sectors(&g, &layout, num_sectors)
                    .unwrap()
                    .to_bits(),
                exp_q_dgg.to_bits()
            );
            assert_eq!(
                degree_gabriel_graph_preservation_with_index_and_sectors(
                    &g,
                    &layout,
                    &tree,
                    num_sectors
                )
                .unwrap()
                .to_bits(),
                exp_q_dgg.to_bits()
            );
            assert_eq!(
                degree_relative_neighborhood_preservation_with_sectors(&g, &layout, num_sectors)
                    .unwrap()
                    .to_bits(),
                exp_q_drng.to_bits()
            );
            assert_eq!(
                degree_relative_neighborhood_preservation_with_index_and_sectors(
                    &g,
                    &layout,
                    &tree,
                    num_sectors
                )
                .unwrap()
                .to_bits(),
                exp_q_drng.to_bits()
            );
        }
    }
}

#[test]
fn test_degree_shape_coincident_points_allow_k_ge_1_and_pass2b_colocated() {
    // 1. Critical rule: coincident vertices at (0, 0) do NOT block dGG when k_{uv} >= 1!
    // Graph: triangle (0, 2, 3) + isolated vertex 1 placed on top of vertex 0.
    // Vertex 0 has deg=2, vertex 2 has deg=2, vertex 3 has deg=2 -> k_{02}=2 >= 1.
    // Vertex 1 at (0,0) is a single witness for (0, 2), so S_GG rejects (0, 2), but dGG admits (0, 2)!
    let g = Graph::<f64>::from_edges(4, &[(0, 2), (2, 3), (3, 0)], None, false, false).unwrap();
    let layout = Layout2d::from_xy(
        vec![0.0, 0.0, 2.0, 1.0],
        vec![0.0, 0.0, 0.0, 3.0_f64.sqrt()],
    )
    .unwrap();
    let tree = build_spatial_index(&layout).unwrap();

    let s_gg = gabriel_graph_edges(&layout).unwrap();
    assert!(!s_gg.contains(&(0, 2)));

    let d_gg = degree_gabriel_graph_edges(&g, &layout).unwrap();
    assert_eq!(d_gg, brute_dgg_edges_2d(&g, &layout));
    assert_eq!(
        degree_gabriel_graph_edges_with_index(&g, &layout, &tree).unwrap(),
        d_gg
    );
    assert!(d_gg.contains(&(0, 2)));
    assert!(d_gg.contains(&(0, 3)));
    // Isolated vertex 1 has deg[1] == 0, so k_{1, 2} == 0 and vertex 0 blocks (1, 2) in dGG!
    assert!(!d_gg.contains(&(1, 2)));

    // 2. Also verify in 3D (non-2D path) that gg_blocked is NOT applied to dGG!
    let l3 = Layout3d::from_xyz(
        vec![0.0, 0.0, 2.0, 1.0],
        vec![0.0, 0.0, 0.0, 3.0_f64.sqrt()],
        vec![0.0, 0.0, 0.0, 0.0],
    )
    .unwrap();
    let t3 = build_spatial_index(&l3).unwrap();
    let d_gg_3d = degree_gabriel_graph_edges(&g, &l3).unwrap();
    assert_eq!(
        degree_gabriel_graph_edges_with_index(&g, &l3, &t3).unwrap(),
        d_gg_3d
    );
    assert!(d_gg_3d.contains(&(0, 2)));
    assert!(!d_gg_3d.contains(&(1, 2)));

    // 3. Large colocated cluster (n = 150) exercising Pass 2b uncovered + coincident witnesses.
    let mut rng = DeterministicRng::from_seed_u64(4242);
    let mut xs = vec![0.0_f64; 130];
    let mut ys = vec![0.0_f64; 130];
    for _ in 0..20 {
        xs.push((rng.next_f64() - 0.5) * 20.0 + 5.0);
        ys.push((rng.next_f64() - 0.5) * 20.0 + 5.0);
    }
    let l150 = Layout2d::from_xy(xs, ys).unwrap();
    let mut e150 = Vec::new();
    for i in 0..149u32 {
        e150.push((i, i + 1));
    }
    let g150 = Graph::<f64>::from_edges(150, &e150, None, false, false).unwrap();
    assert_eq!(
        degree_gabriel_graph_edges(&g150, &l150).unwrap(),
        brute_dgg_edges_2d(&g150, &l150)
    );
    assert_eq!(
        degree_relative_neighborhood_edges(&g150, &l150).unwrap(),
        brute_drng_edges_2d(&g150, &l150)
    );
}

#[test]
fn test_degree_proximity_high_degree_hub_geometric_doubling_parity() {
    // Hub vertex 0 has deg = 340 (need = 341), exceeding the former 1024 / 16 retry ceiling
    // in a clustered 500-vertex point cloud. Geometric doubling up to 64 * need closes all
    // 16 angular sectors while preserving exact brute-force dRNG / dGG / sampled_dRNG parity.
    let n = 500usize;
    let mut rng = DeterministicRng::from_seed_u64(90_340);
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    xs.push(0.0);
    ys.push(0.0);
    // Concentrate 420 points in a tight upper-right quadrant so k <= 1024 leaves sectors open,
    // plus 79 points distributed across all remaining quadrants.
    for i in 1..n {
        if i <= 420 {
            let r = 0.2 + 0.8 * rng.next_f64();
            let theta = 0.05 + 0.4 * rng.next_f64();
            xs.push(r * theta.cos());
            ys.push(r * theta.sin());
        } else {
            let r = 1.5 + 3.0 * rng.next_f64();
            let theta = 2.0 * std::f64::consts::PI * ((i - 420) as f64) / 79.0;
            xs.push(r * theta.cos());
            ys.push(r * theta.sin());
        }
    }
    let layout = Layout2d::from_xy(xs, ys).unwrap();
    let mut edges = Vec::with_capacity(420);
    for v in 1..=340u32 {
        edges.push((0, v));
    }
    for u in 341..499u32 {
        edges.push((u, u + 1));
    }
    let g = Graph::<f64>::from_edges(n, &edges, None, false, false).unwrap();

    let got_drng = degree_relative_neighborhood_edges(&g, &layout).unwrap();
    let exp_drng = brute_drng_edges_2d(&g, &layout);
    assert_eq!(got_drng, exp_drng, "dRNG hub discrepancy");

    let got_dgg = degree_gabriel_graph_edges(&g, &layout).unwrap();
    let exp_dgg = brute_dgg_edges_2d(&g, &layout);
    assert_eq!(got_dgg, exp_dgg, "dGG hub discrepancy");

    let full_drng = degree_relative_neighborhood_preservation(&g, &layout).unwrap();
    let samp_all_drng =
        sampled_degree_relative_neighborhood_preservation(&g, &layout, n, 42).unwrap();
    assert!((full_drng - samp_all_drng).abs() < 1e-12);
}
