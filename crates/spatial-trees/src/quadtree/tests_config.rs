use egraph_core::{CoreError, Layout2d};

use super::*;

#[test]
fn test_quadtree_config_defaults_validation_and_deep_stack() {
    let mut tree = ArenaQuadtree2d::<f64>::new();
    assert_eq!(tree.max_depth(), 32);
    assert_eq!(tree.coincident_dist_sq().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(tree.entropy_min_dist().to_bits(), 1e-6_f64.to_bits());
    assert!(tree.traversal_stack.capacity() > 3 * 32);
    tree.validate().unwrap();

    // Invalid updates reject fail-fast without mutating stored configuration.
    assert!(matches!(
        tree.set_max_depth(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(tree.max_depth(), 32);
    assert!(matches!(
        tree.set_coincident_dist_sq(-1.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        tree.set_coincident_dist_sq(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(tree.coincident_dist_sq(), 1e-12);
    assert!(matches!(
        tree.set_entropy_min_dist(-0.1),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        tree.set_entropy_min_dist(f64::INFINITY),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(tree.entropy_min_dist(), 1e-6);

    // Deep max_depth (> 32) pre-reserves reusable traversal_stack with zero extra allocation during steps.
    for depth in [1usize, 32, 64, 128] {
        let mut xs = Vec::with_capacity(depth + 2);
        let mut ys = Vec::with_capacity(depth + 2);
        for k in 0..=depth {
            let s = 2.0_f64.powi(-(k as i32));
            xs.push(s);
            ys.push(s);
        }
        xs.push(0.0);
        ys.push(0.0);
        let layout = Layout2d::from_xy(xs, ys).unwrap();

        let mut deep_tree = ArenaQuadtree2d::<f64>::new()
            .with_max_depth(depth)
            .with_coincident_dist_sq(0.0)
            .with_entropy_min_dist(0.0);
        deep_tree.build(&layout).unwrap();
        let cap_before = deep_tree.traversal_stack.capacity();
        assert!(cap_before > 3 * depth);

        let mut fx = vec![0.0; layout.len()];
        let mut fy = vec![0.0; layout.len()];
        deep_tree
            .compute_kl_repulsion(0.5, &mut fx, &mut fy)
            .unwrap();
        deep_tree
            .compute_coulomb_repulsion(0.5, 1e-4, &mut fx, &mut fy)
            .unwrap();
        deep_tree
            .compute_entropy_repulsion(0.5, 0.1, &mut fx, &mut fy)
            .unwrap();
        assert_eq!(deep_tree.traversal_stack.capacity(), cap_before);
        assert!(fx.iter().all(|v| v.is_finite()));
        assert!(fy.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn test_quadtree_capacity_overflow_and_rollback() {
    let mut tree = ArenaQuadtree2d::<f64>::new();
    let cap_limit_plus_one = (isize::MAX as usize) / std::mem::size_of::<u32>() + 1;

    // Oversized max_depth (fitting usize for 3*d+1, or overflowing) must fail fast without mutating.
    for bad_depth in [usize::MAX, (isize::MAX as usize) / 3, cap_limit_plus_one] {
        assert!(matches!(
            tree.set_max_depth(bad_depth),
            Err(CoreError::InvalidInput(_))
        ));
        assert_eq!(tree.max_depth(), 32);
    }

    // Builders (`with_max_depth`) must never panic on oversized values; `validate()` must reject cleanly.
    for bad_depth in [usize::MAX, (isize::MAX as usize) / 3] {
        let invalid = ArenaQuadtree2d::<f64>::new().with_max_depth(bad_depth);
        assert_eq!(invalid.max_depth(), bad_depth);
        assert!(matches!(
            invalid.validate(),
            Err(CoreError::InvalidInput(_))
        ));
    }
}
