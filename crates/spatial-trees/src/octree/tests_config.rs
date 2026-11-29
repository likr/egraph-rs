use egraph_core::{CoreError, Layout3d};

use super::*;

#[test]
fn test_octree_config_defaults_validation_and_deep_stack_zero_alloc() {
    let mut tree = ArenaOctree3d::<f64>::new();
    assert_eq!(tree.max_depth(), 32);
    assert_eq!(tree.coincident_dist_sq().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(tree.entropy_min_dist().to_bits(), 1e-6_f64.to_bits());
    assert_eq!(tree.traversal_stack_cap(), 256);
    assert!(tree.traversal_stack.capacity() >= 256);
    tree.validate().unwrap();

    // Invalid updates reject fail-fast without mutating prior configuration.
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
        tree.set_entropy_min_dist(-1e-3),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        tree.set_entropy_min_dist(f64::INFINITY),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(tree.entropy_min_dist(), 1e-6);
    assert!(matches!(
        tree.set_traversal_stack_cap(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(tree.traversal_stack_cap(), 256);

    // Arbitrary max_depth in {1, 32, 64, 128} traverses with zero panics and zero extra allocs.
    for depth in [1usize, 32, 64, 128] {
        let mut xs = Vec::with_capacity(depth + 2);
        let mut ys = Vec::with_capacity(depth + 2);
        let mut zs = Vec::with_capacity(depth + 2);
        for k in 0..=depth {
            let s = 2.0_f64.powi(-(k as i32));
            xs.push(s);
            ys.push(s);
            zs.push(s);
        }
        xs.push(0.0);
        ys.push(0.0);
        zs.push(0.0);
        let layout = Layout3d::from_xyz(xs, ys, zs).unwrap();

        let mut deep_tree = ArenaOctree3d::<f64>::new()
            .with_max_depth(depth)
            .with_coincident_dist_sq(0.0)
            .with_entropy_min_dist(0.0)
            .with_traversal_stack_cap(1);
        deep_tree.build_3d(&layout).unwrap();
        let cap_before = deep_tree.traversal_stack.capacity();
        assert!(cap_before > 7 * depth);

        let n = layout.len();
        let mut fx = vec![0.0; n];
        let mut fy = vec![0.0; n];
        let mut fz = vec![0.0; n];
        deep_tree
            .compute_kl_repulsion(0.5, &mut fx, &mut fy, &mut fz)
            .unwrap();
        deep_tree
            .compute_coulomb_repulsion(0.5, 1e-4, &mut fx, &mut fy, &mut fz)
            .unwrap();
        deep_tree
            .compute_maxent_repulsion(0.5, 0.5, 1e-4, &mut fx, &mut fy, &mut fz)
            .unwrap();
        deep_tree
            .compute_entropy_repulsion(0.5, 0.1, &mut fx, &mut fy, &mut fz)
            .unwrap();
        assert_eq!(deep_tree.traversal_stack.capacity(), cap_before);
        assert!(fx.iter().all(|v| v.is_finite()));
        assert!(fy.iter().all(|v| v.is_finite()));
        assert!(fz.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn test_octree_capacity_overflow_and_rollback() {
    let mut tree = ArenaOctree3d::<f64>::new();
    let cap_limit_plus_one = (isize::MAX as usize) / std::mem::size_of::<u32>() + 1;

    // Oversized traversal_stack_cap must fail fast without panicking or mutating `self`.
    for bad_cap in [usize::MAX, cap_limit_plus_one] {
        assert!(matches!(
            tree.set_traversal_stack_cap(bad_cap),
            Err(CoreError::InvalidInput(_))
        ));
        assert_eq!(tree.traversal_stack_cap(), 256);
    }

    // Oversized max_depth (fitting usize for 7*d+1, or overflowing) must fail fast without mutating.
    for bad_depth in [usize::MAX, (isize::MAX as usize) / 7, cap_limit_plus_one] {
        assert!(matches!(
            tree.set_max_depth(bad_depth),
            Err(CoreError::InvalidInput(_))
        ));
        assert_eq!(tree.max_depth(), 32);
    }

    // Builders (`with_*`) must never panic on oversized values; `validate()` must reject cleanly.
    for bad_depth in [usize::MAX, (isize::MAX as usize) / 7] {
        let invalid = ArenaOctree3d::<f64>::new().with_max_depth(bad_depth);
        assert_eq!(invalid.max_depth(), bad_depth);
        assert!(matches!(
            invalid.validate(),
            Err(CoreError::InvalidInput(_))
        ));
    }
    for bad_cap in [usize::MAX, cap_limit_plus_one] {
        let invalid = ArenaOctree3d::<f64>::new().with_traversal_stack_cap(bad_cap);
        assert_eq!(invalid.traversal_stack_cap(), bad_cap);
        assert!(matches!(
            invalid.validate(),
            Err(CoreError::InvalidInput(_))
        ));
    }
}
