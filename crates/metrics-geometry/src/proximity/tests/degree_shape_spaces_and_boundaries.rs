use std::collections::BTreeSet;
use std::f64::consts::TAU;

use egraph_core::{
    CoreError, CoreResult, DeterministicRng, Graph, Layout2d, Layout3d, LayoutNd, LayoutStorage,
    ManifoldKind, ManifoldLayout2d, MetricSpace,
};
use egraph_spatial_trees::StaticKdTree;

use crate::spatial_index::{build_spatial_index, dist_sq_f64};

use super::super::*;
use super::simple_degrees;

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
fn test_degree_shape_nd_f32_manifold_and_custom_metric() {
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
}

#[test]
fn test_degree_shape_boundaries_directed_and_errors() {
    // N = 0, N = 1, disconnected, directed symmetrization, self-loops, and fail-fast checks.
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
