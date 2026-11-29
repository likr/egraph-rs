use egraph_core::{
    CoreError, DeterministicRng, Graph, Layout2d, Layout3d, ManifoldKind, ManifoldLayout2d,
};

use crate::spatial_index::build_spatial_index;

use super::super::*;
use super::{brute_gg_edges, brute_rng_edges};

#[test]
fn test_proximity_with_sectors_validation_and_exact_parity() {
    let empty_layout = Layout2d::<f64>::zeros(0);
    let empty_graph = Graph::<f64>::from_edges(0, &[], None, false, false).unwrap();
    let empty_tree = build_spatial_index(&empty_layout).unwrap();

    // Fail-fast rejection of num_sectors == 0 across empty, indexed, and non-Euclidean layouts.
    assert!(matches!(
        relative_neighborhood_edges_with_sectors(&empty_layout, 0),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        relative_neighborhood_edges_with_index_and_sectors(&empty_layout, &empty_tree, 0),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        gabriel_graph_edges_with_sectors(&empty_layout, 0),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        gabriel_graph_edges_with_index_and_sectors(&empty_layout, &empty_tree, 0),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        relative_neighborhood_preservation_with_sectors(&empty_graph, &empty_layout, 0),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        relative_neighborhood_preservation_with_index_and_sectors(
            &empty_graph,
            &empty_layout,
            &empty_tree,
            0
        ),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        gabriel_graph_preservation_with_sectors(&empty_graph, &empty_layout, 0),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        gabriel_graph_preservation_with_index_and_sectors(
            &empty_graph,
            &empty_layout,
            &empty_tree,
            0
        ),
        Err(CoreError::InvalidInput(_))
    ));

    let l3d = Layout3d::<f64>::zeros(3);
    assert!(matches!(
        gabriel_graph_edges_with_sectors(&l3d, 0),
        Err(CoreError::InvalidInput(_))
    ));
    let ml = ManifoldLayout2d::<f64>::init(ManifoldKind::Spherical, 3, 7, 1.0).unwrap();
    assert!(matches!(
        relative_neighborhood_edges_with_sectors(&ml, 0),
        Err(CoreError::InvalidInput(_))
    ));

    // Random 2D layout: verify num_sectors in {1, 4, 16, 32} matches brute-force RNG/GG exactly.
    let n = 45;
    let mut rng = DeterministicRng::from_seed_u64(31415);
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for _ in 0..n {
        xs.push((rng.next_f64() - 0.5) * 10.0);
        ys.push((rng.next_f64() - 0.5) * 10.0);
    }
    let layout = Layout2d::from_xy(xs, ys).unwrap();
    let tree = build_spatial_index(&layout).unwrap();
    let edges: Vec<(u32, u32)> = (0..(n as u32 - 1)).map(|i| (i, i + 1)).collect();
    let g = Graph::<f64>::from_edges(n, &edges, None, false, false).unwrap();

    let exp_gg = brute_gg_edges(&layout);
    let exp_rng = brute_rng_edges(&layout);
    let exp_s_gg = gabriel_graph_preservation(&g, &layout).unwrap();
    let exp_s_rng = relative_neighborhood_preservation(&g, &layout).unwrap();

    for num_sectors in [1usize, 2, 3, 4, 16, 32] {
        assert_eq!(
            gabriel_graph_edges_with_sectors(&layout, num_sectors).unwrap(),
            exp_gg
        );
        assert_eq!(
            gabriel_graph_edges_with_index_and_sectors(&layout, &tree, num_sectors).unwrap(),
            exp_gg
        );
        assert_eq!(
            relative_neighborhood_edges_with_sectors(&layout, num_sectors).unwrap(),
            exp_rng
        );
        assert_eq!(
            relative_neighborhood_edges_with_index_and_sectors(&layout, &tree, num_sectors)
                .unwrap(),
            exp_rng
        );
        assert_eq!(
            gabriel_graph_preservation_with_sectors(&g, &layout, num_sectors)
                .unwrap()
                .to_bits(),
            exp_s_gg.to_bits()
        );
        assert_eq!(
            gabriel_graph_preservation_with_index_and_sectors(&g, &layout, &tree, num_sectors)
                .unwrap()
                .to_bits(),
            exp_s_gg.to_bits()
        );
        assert_eq!(
            relative_neighborhood_preservation_with_sectors(&g, &layout, num_sectors)
                .unwrap()
                .to_bits(),
            exp_s_rng.to_bits()
        );
        assert_eq!(
            relative_neighborhood_preservation_with_index_and_sectors(
                &g,
                &layout,
                &tree,
                num_sectors
            )
            .unwrap()
            .to_bits(),
            exp_s_rng.to_bits()
        );
    }
}
