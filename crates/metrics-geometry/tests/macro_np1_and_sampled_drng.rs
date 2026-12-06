use egraph_core::{CoreError, Graph, Layout2d, Layout3d, LayoutNd, ManifoldKind, ManifoldLayout2d};
use egraph_metrics_geometry::{
    degree_relative_neighborhood_preservation, neighborhood_preservation_1hop,
    neighborhood_preservation_1hop_macro, neighborhood_preservation_1hop_macro_with_index,
    sampled_degree_relative_neighborhood_preservation,
    sampled_degree_relative_neighborhood_preservation_with_index,
    sampled_neighborhood_preservation_1hop_macro,
    sampled_neighborhood_preservation_1hop_macro_with_index,
};
use egraph_spatial_trees::StaticKdTree;

fn grid_graph(rows: usize, cols: usize) -> Graph<()> {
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
    Graph::from_unweighted_edges(rows * cols, &edges, false, false).unwrap()
}

#[test]
fn np1_macro_distinguishes_micro_on_star_and_matches_sampled_full() {
    // Star graph: center 0 has deg 8; leaves 1..=8 have deg 1.
    // Place leaves tightly in a cluster away from center 0 so center has 100% overlap
    // (its 8 nearest neighbors are all 8 leaves -> J(0)=1.0), while each leaf's 1 nearest
    // neighbor is another leaf rather than center 0 -> J(leaf)=0.0.
    // Micro NP1 = (8 + 0) / (8 + 8 + 8) = 8 / 24 = 1/3.
    // Macro NP1 = (1.0 + 8 * 0.0) / 9 = 1/9.
    let edges: Vec<(u32, u32)> = (1..=8u32).map(|v| (0, v)).collect();
    let star = Graph::<()>::from_unweighted_edges(9, &edges, false, false).unwrap();
    let xs = vec![100.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7];
    let ys = vec![0.0; 9];
    let layout = Layout2d::from_xy(xs, ys).unwrap();
    let kd = StaticKdTree::<2, f64>::from_euclidean(&layout).unwrap();

    let micro = neighborhood_preservation_1hop(&star, &layout).unwrap();
    let macro_np1 = neighborhood_preservation_1hop_macro(&star, &layout).unwrap();
    let macro_idx = neighborhood_preservation_1hop_macro_with_index(&star, &layout, &kd).unwrap();
    let sampled_full =
        sampled_neighborhood_preservation_1hop_macro(&star, &layout, 100, 42).unwrap();
    let sampled_full_idx =
        sampled_neighborhood_preservation_1hop_macro_with_index(&star, &layout, &kd, 9, 42)
            .unwrap();

    assert!((micro - 1.0 / 3.0).abs() < 1e-12, "micro={micro}");
    assert!((macro_np1 - 1.0 / 9.0).abs() < 1e-12, "macro={macro_np1}");
    assert_eq!(macro_np1.to_bits(), macro_idx.to_bits());
    assert_eq!(macro_np1.to_bits(), sampled_full.to_bits());
    assert_eq!(macro_np1.to_bits(), sampled_full_idx.to_bits());

    // Partial sampling determinism and bounds.
    let s1 = sampled_neighborhood_preservation_1hop_macro(&star, &layout, 4, 7).unwrap();
    let s2 = sampled_neighborhood_preservation_1hop_macro(&star, &layout, 4, 7).unwrap();
    assert_eq!(s1.to_bits(), s2.to_bits());
    assert!((0.0..=1.0).contains(&s1));

    // Empty, singleton, edgeless edge cases & fail-fast on num_samples == 0.
    let g0 = Graph::<()>::from_unweighted_edges(0, &[], false, false).unwrap();
    let l0 = Layout2d::<f64>::zeros(0);
    assert_eq!(neighborhood_preservation_1hop_macro(&g0, &l0).unwrap(), 0.0);
    let g_edgeless = Graph::<()>::from_unweighted_edges(4, &[], false, false).unwrap();
    let l4 = Layout2d::<f64>::init(4, 1, 1.0).unwrap();
    assert_eq!(
        neighborhood_preservation_1hop_macro(&g_edgeless, &l4).unwrap(),
        0.0
    );
    assert!(matches!(
        sampled_neighborhood_preservation_1hop_macro(&star, &layout, 0, 1),
        Err(CoreError::InvalidInput(_))
    ));
}

#[test]
fn sampled_drng_matches_exact_when_full_across_2d_3d_nd_and_manifold() {
    let g = grid_graph(4, 4);
    let n = g.num_nodes();

    // 2D
    let l2 = Layout2d::<f64>::init(n, 13, 2.0).unwrap();
    let kd2 = StaticKdTree::<2, f64>::from_euclidean(&l2).unwrap();
    let exact2 = degree_relative_neighborhood_preservation(&g, &l2).unwrap();
    let full2 = sampled_degree_relative_neighborhood_preservation(&g, &l2, n, 42).unwrap();
    let full2_idx =
        sampled_degree_relative_neighborhood_preservation_with_index(&g, &l2, &kd2, 100, 42)
            .unwrap();
    assert!((exact2 - full2).abs() < 1e-12, "2D: {exact2} vs {full2}");
    assert_eq!(full2.to_bits(), full2_idx.to_bits());

    let sub_a = sampled_degree_relative_neighborhood_preservation(&g, &l2, 6, 99).unwrap();
    let sub_b =
        sampled_degree_relative_neighborhood_preservation_with_index(&g, &l2, &kd2, 6, 99).unwrap();
    assert_eq!(sub_a.to_bits(), sub_b.to_bits());
    assert!((0.0..=1.0).contains(&sub_a));

    // 3D
    let l3 = Layout3d::<f64>::init(n, 17, 2.0).unwrap();
    let exact3 = degree_relative_neighborhood_preservation(&g, &l3).unwrap();
    let full3 = sampled_degree_relative_neighborhood_preservation(&g, &l3, n, 1).unwrap();
    assert!((exact3 - full3).abs() < 1e-12, "3D: {exact3} vs {full3}");

    // ND (4D)
    let l4 = LayoutNd::<f64>::init(n, 4, 21, 2.0).unwrap();
    let exact4 = degree_relative_neighborhood_preservation(&g, &l4).unwrap();
    let full4 = sampled_degree_relative_neighborhood_preservation(&g, &l4, n, 1).unwrap();
    assert!((exact4 - full4).abs() < 1e-12, "4D: {exact4} vs {full4}");

    // Manifold (Hyperbolic Poincare)
    let lm = ManifoldLayout2d::<f64>::init(ManifoldKind::HyperbolicPoincare, n, 23, 0.5).unwrap();
    let exact_m = degree_relative_neighborhood_preservation(&g, &lm).unwrap();
    let full_m = sampled_degree_relative_neighborhood_preservation(&g, &lm, n, 1).unwrap();
    assert!(
        (exact_m - full_m).abs() < 1e-12,
        "Manifold: {exact_m} vs {full_m}"
    );

    // Empty, singleton, fail-fast on num_samples == 0.
    let g0 = Graph::<()>::from_unweighted_edges(0, &[], false, false).unwrap();
    assert_eq!(
        sampled_degree_relative_neighborhood_preservation(&g0, &Layout2d::<f64>::zeros(0), 5, 1)
            .unwrap(),
        0.0
    );
    let g1 = Graph::<()>::from_unweighted_edges(1, &[], false, false).unwrap();
    assert_eq!(
        sampled_degree_relative_neighborhood_preservation(&g1, &Layout2d::<f64>::zeros(1), 5, 1)
            .unwrap(),
        1.0
    );
    assert!(matches!(
        sampled_degree_relative_neighborhood_preservation(&g, &l2, 0, 1),
        Err(CoreError::InvalidInput(_))
    ));
}
