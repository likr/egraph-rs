use std::collections::BTreeSet;
use std::f64::consts::TAU;

use egraph_core::{
    CoreError, CoreResult, DeterministicRng, Graph, Layout2d, Layout3d, LayoutNd, LayoutStorage,
    ManifoldKind, ManifoldLayout2d, MetricSpace,
};
use egraph_spatial_trees::StaticKdTree;

use crate::build_undirected_adjacency;
use crate::spatial_index::{build_spatial_index, dist_sq_f64};

use super::super::*;

fn simple_degrees<W>(graph: &Graph<W>) -> Vec<usize> {
    build_undirected_adjacency(graph)
        .into_iter()
        .map(|nbrs| nbrs.len())
        .collect()
}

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

fn brute_dgg_edges_nd<W>(graph: &Graph<W>, layout: &LayoutNd<f64>) -> Vec<(u32, u32)> {
    let n = layout.num_nodes();
    let dims = layout.dims();
    let coords = layout.coords();
    let deg = simple_degrees(graph);
    let mut out = Vec::new();
    for i in 0..n {
        let pi = &coords[i * dims..(i + 1) * dims];
        for j in (i + 1)..n {
            let pj = &coords[j * dims..(j + 1) * dims];
            let d_ij_sq = dist_sq_f64(pi, pj);
            if d_ij_sq <= 0.0 {
                continue;
            }
            let k_uv = deg[i].min(deg[j]);
            let mut witnesses = 0usize;
            for r in 0..n {
                if r == i || r == j {
                    continue;
                }
                let pr = &coords[r * dims..(r + 1) * dims];
                let d_ir_sq = dist_sq_f64(pi, pr);
                let d_jr_sq = dist_sq_f64(pj, pr);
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

fn brute_drng_edges_nd<W>(graph: &Graph<W>, layout: &LayoutNd<f64>) -> Vec<(u32, u32)> {
    let n = layout.num_nodes();
    let dims = layout.dims();
    let coords = layout.coords();
    let deg = simple_degrees(graph);
    let mut out = Vec::new();
    for i in 0..n {
        let pi = &coords[i * dims..(i + 1) * dims];
        for j in (i + 1)..n {
            let pj = &coords[j * dims..(j + 1) * dims];
            let d_ij_sq = dist_sq_f64(pi, pj);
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
                let pr = &coords[r * dims..(r + 1) * dims];
                let d_ir_sq = dist_sq_f64(pi, pr);
                let d_jr_sq = dist_sq_f64(pj, pr);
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

struct CustomMetric3d {
    pts: Vec<[f64; 3]>,
}

impl LayoutStorage for CustomMetric3d {
    type Scalar = f64;

    fn len(&self) -> usize {
        self.pts.len()
    }

    fn validate_finite(&self) -> CoreResult<()> {
        if self.pts.iter().all(|p| p.iter().all(|c| c.is_finite())) {
            Ok(())
        } else {
            Err(CoreError::non_finite("CustomMetric3d"))
        }
    }
}

impl MetricSpace for CustomMetric3d {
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
    // Wait: vertex 0 has deg=2, vertex 2 has deg=2, vertex 3 has deg=2 -> k_{02}=2 >= 1.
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
fn test_degree_shape_nd_f32_manifold_custom_metric_and_boundaries() {
    // 1. Multi-dimensional brute-force oracle across dims in {1, 3, 4, 8, 10}.
    for dims in [1usize, 3, 4, 8, 10] {
        let mut rng = DeterministicRng::from_seed_u64(700 + dims as u64);
        let n = 36usize;
        let mut coords = Vec::with_capacity(n * dims);
        for i in 0..n {
            for _ in 0..dims {
                let scale = if i < 28 { 4.0 } else { 50.0 };
                coords.push((rng.next_f64() - 0.5) * scale);
            }
        }
        // Duplicate pair at indices 0 and 1.
        for d in 0..dims {
            coords[d] = 0.0;
            coords[dims + d] = 0.0;
        }
        let lnd = LayoutNd::from_flat(n, dims, &coords).unwrap();
        let idx = build_spatial_index(&lnd).unwrap();
        let edges: Vec<(u32, u32)> = (0..n as u32)
            .flat_map(|u| {
                ((u + 1)..n as u32)
                    .filter(move |&v| (u + v) % 5 == 0)
                    .map(move |v| (u, v))
            })
            .collect();
        let g = Graph::<()>::from_unweighted_edges(n, &edges, false, false).unwrap();

        let exp_dgg = brute_dgg_edges_nd(&g, &lnd);
        let exp_drng = brute_drng_edges_nd(&g, &lnd);
        assert_eq!(degree_gabriel_graph_edges(&g, &lnd).unwrap(), exp_dgg);
        assert_eq!(
            degree_gabriel_graph_edges_with_index(&g, &lnd, &idx).unwrap(),
            exp_dgg
        );
        assert_eq!(
            degree_relative_neighborhood_edges(&g, &lnd).unwrap(),
            exp_drng
        );
        assert_eq!(
            degree_relative_neighborhood_edges_with_index(&g, &lnd, &idx).unwrap(),
            exp_drng
        );
    }

    // 2. Layout3d (f32 and f64) vs CustomMetric3d parity + ManifoldLayout2d all kinds.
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
    let pts3: Vec<[f64; 3]> = (0..6).map(|i| [l3.x()[i], l3.y()[i], l3.z()[i]]).collect();
    let cust = CustomMetric3d { pts: pts3 };
    assert_eq!(
        degree_gabriel_graph_edges(&g6, &l3).unwrap(),
        degree_gabriel_graph_edges(&g6, &cust).unwrap()
    );
    assert_eq!(
        degree_relative_neighborhood_edges(&g6, &l3).unwrap(),
        degree_relative_neighborhood_edges(&g6, &cust).unwrap()
    );

    let l2_32 = Layout2d::from_xy(
        vec![0.0_f32, 1.0, 0.5, 2.0, 3.0, 2.5],
        vec![0.0_f32, 0.0, 0.8, 1.0, 1.0, 1.8],
    )
    .unwrap();
    assert!((0.0..=1.0).contains(&degree_gabriel_graph_preservation(&g6, &l2_32).unwrap()));
    assert!((0.0..=1.0).contains(&degree_relative_neighborhood_preservation(&g6, &l2_32).unwrap()));

    for kind in [
        ManifoldKind::HyperbolicPoincare,
        ManifoldKind::HyperbolicLorentz,
        ManifoldKind::Spherical,
        ManifoldKind::Torus2d,
    ] {
        let mut ml = ManifoldLayout2d::<f64>::init(kind, 12, 91, 0.6).unwrap();
        if kind == ManifoldKind::Torus2d {
            ml.set_torus_extents(2.2, 0.9).unwrap();
        } else {
            ml.set_scale(1.8).unwrap();
        }
        let g_ml = Graph::<f64>::from_edges(
            12,
            &(0..11u32)
                .map(|i| (i, i + 1))
                .chain([(0, 2), (3, 5), (6, 8)])
                .collect::<Vec<_>>(),
            None,
            false,
            false,
        )
        .unwrap();
        let dgg = degree_gabriel_graph_edges(&g_ml, &ml).unwrap();
        let drng = degree_relative_neighborhood_edges(&g_ml, &ml).unwrap();
        let set_dgg: BTreeSet<_> = dgg.iter().copied().collect();
        assert!(drng.iter().all(|e| set_dgg.contains(e)));
        assert!((0.0..=1.0).contains(&degree_gabriel_graph_preservation(&g_ml, &ml).unwrap()));
        assert!(
            (0.0..=1.0).contains(&degree_relative_neighborhood_preservation(&g_ml, &ml).unwrap())
        );
    }

    // 3. N = 0, N = 1, disconnected, directed symmetrization, self-loops, and fail-fast checks.
    let g0 = Graph::<f64>::from_edges(0, &[], None, false, false).unwrap();
    let l0 = Layout2d::<f64>::zeros(0);
    let t0 = build_spatial_index(&l0).unwrap();
    assert!(degree_gabriel_graph_edges(&g0, &l0).unwrap().is_empty());
    assert!(
        degree_relative_neighborhood_edges(&g0, &l0)
            .unwrap()
            .is_empty()
    );
    assert_eq!(degree_gabriel_graph_preservation(&g0, &l0).unwrap(), 0.0);
    assert_eq!(
        degree_relative_neighborhood_preservation(&g0, &l0).unwrap(),
        0.0
    );
    assert!(matches!(
        degree_gabriel_graph_edges_with_sectors(&g0, &l0, 0),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        degree_relative_neighborhood_preservation_with_index_and_sectors(&g0, &l0, &t0, 0),
        Err(CoreError::InvalidInput(_))
    ));

    let g1 = Graph::<f64>::from_edges(1, &[], None, false, false).unwrap();
    let l1 = Layout2d::from_xy(vec![1.0], vec![2.0]).unwrap();
    let t1 = build_spatial_index(&l1).unwrap();
    assert!(degree_gabriel_graph_edges(&g1, &l1).unwrap().is_empty());
    assert_eq!(degree_gabriel_graph_preservation(&g1, &l1).unwrap(), 1.0);
    assert_eq!(
        degree_relative_neighborhood_preservation_with_index(&g1, &l1, &t1).unwrap(),
        1.0
    );

    // Directed reciprocal + self-loop + duplicate edges match undirected simple graph bit-for-bit.
    let dirty = [
        (0_u32, 0_u32),
        (0, 1),
        (1, 0),
        (0, 1),
        (1, 2),
        (2, 0),
        (3, 4),
    ];
    let g_undir = Graph::<f64>::from_edges(6, &dirty, None, false, true).unwrap();
    let g_dir = Graph::<f64>::from_edges(6, &dirty, None, true, true).unwrap();
    let l_dir = Layout2d::from_xy(
        vec![0.0, 1.0, 0.5, 4.0, 5.0, 8.0],
        vec![0.0, 0.0, 0.9, 0.0, 0.2, (TAU / 6.0).sin()],
    )
    .unwrap();
    assert_eq!(
        degree_gabriel_graph_edges(&g_undir, &l_dir).unwrap(),
        degree_gabriel_graph_edges(&g_dir, &l_dir).unwrap()
    );
    assert_eq!(
        degree_relative_neighborhood_preservation(&g_undir, &l_dir)
            .unwrap()
            .to_bits(),
        degree_relative_neighborhood_preservation(&g_dir, &l_dir)
            .unwrap()
            .to_bits()
    );

    // Non-finite and dimension mismatch errors.
    let l_nan = Layout2d::from_xy(vec![f64::NAN], vec![0.0]).unwrap();
    assert!(matches!(
        degree_gabriel_graph_edges(&g1, &l_nan),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        degree_relative_neighborhood_preservation(&g1, &l_nan),
        Err(CoreError::NonFiniteValue { .. })
    ));
    let l_wrong = Layout2d::<f64>::zeros(2);
    let t_wrong = StaticKdTree::<2, f64>::from_layout(&l_wrong).unwrap();
    assert!(matches!(
        degree_gabriel_graph_edges(&g1, &l_wrong),
        Err(CoreError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        degree_gabriel_graph_edges_with_index(&g1, &l1, &t_wrong),
        Err(CoreError::DimensionMismatch { .. })
    ));
}
