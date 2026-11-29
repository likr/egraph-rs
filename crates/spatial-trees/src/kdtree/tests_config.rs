use egraph_core::{CoreError, DeterministicRng, LayoutNd};

use super::*;

#[test]
fn test_kdtree_leaf_size_defaults_validation_and_query_equivalence() {
    let mut rng = DeterministicRng::from_seed_u64(4242);
    let n = 64usize;
    let mut pts = Vec::with_capacity(n);
    let mut flat = Vec::with_capacity(n * 2);
    for _ in 0..n {
        let x = rng.next_f64() * 10.0 - 5.0;
        let y = rng.next_f64() * 10.0 - 5.0;
        pts.push([x, y]);
        flat.push(x);
        flat.push(y);
    }

    let mut static_tree = StaticKdTree::build(&pts).unwrap();
    assert_eq!(static_tree.leaf_size(), 16);
    static_tree.validate().unwrap();
    let baseline = static_tree.k_nearest(&[0.5, -0.5], 5).unwrap();

    // Invalid leaf_size rejected fail-fast without mutating stored value.
    assert!(matches!(
        static_tree.set_leaf_size(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(static_tree.leaf_size(), 16);

    // Changing leaf_size rebuilds nodes and preserves exact k-NN results.
    static_tree.set_leaf_size(2).unwrap();
    assert_eq!(static_tree.leaf_size(), 2);
    assert_eq!(static_tree.k_nearest(&[0.5, -0.5], 5).unwrap(), baseline);

    let rebuilt = StaticKdTree::build(&pts).unwrap().with_leaf_size(32);
    assert_eq!(rebuilt.leaf_size(), 32);
    assert_eq!(rebuilt.k_nearest(&[0.5, -0.5], 5).unwrap(), baseline);

    let layout_nd = LayoutNd::from_flat(n, 2, &flat).unwrap();
    let mut dyn_tree = DynamicKdTree::from_layout_nd(&layout_nd).unwrap();
    assert_eq!(dyn_tree.leaf_size(), 16);
    dyn_tree.validate().unwrap();
    let dyn_baseline = dyn_tree.k_nearest(&[0.5, -0.5], 5).unwrap();

    assert!(matches!(
        dyn_tree.set_leaf_size(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(dyn_tree.leaf_size(), 16);

    dyn_tree.set_leaf_size(3).unwrap();
    assert_eq!(dyn_tree.leaf_size(), 3);
    assert_eq!(dyn_tree.k_nearest(&[0.5, -0.5], 5).unwrap(), dyn_baseline);

    let dyn_rebuilt = DynamicKdTree::from_layout_nd(&layout_nd)
        .unwrap()
        .with_leaf_size(40);
    assert_eq!(dyn_rebuilt.leaf_size(), 40);
    assert_eq!(
        dyn_rebuilt.k_nearest(&[0.5, -0.5], 5).unwrap(),
        dyn_baseline
    );
}
