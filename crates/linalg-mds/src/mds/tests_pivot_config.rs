use egraph_core::{CoreError, Graph, Layout2d, LayoutGenerator};

use super::*;

#[test]
fn test_pivot_mds_config_defaults_validation_and_tile_nodes_equivalence() {
    let mut cfg = PivotMdsConfig::default();
    assert_eq!(cfg.dims(), None);
    assert_eq!(cfg.num_pivots(), 50);
    assert_eq!(cfg.min_degree(), 2);
    assert_eq!(cfg.seed(), 42);
    assert_eq!(cfg.target_std().map(f64::to_bits), Some(1.0_f64.to_bits()));
    assert_eq!(cfg.tile_nodes(), 256);
    cfg.validate().unwrap();

    // Invalid set_* rejects fail-fast and rolls back without mutating prior values.
    assert!(matches!(
        cfg.set_dims(Some(0)),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg.dims(), None);
    assert!(matches!(
        cfg.set_num_pivots(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg.num_pivots(), 50);
    assert!(matches!(
        cfg.set_target_std(Some(0.0)),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        cfg.set_target_std(Some(f64::NAN)),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg.target_std(), Some(1.0));
    assert!(matches!(
        cfg.set_tile_nodes(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg.tile_nodes(), 256);

    // Custom tile_nodes preserves exact output on a path graph and updates PivotMds::config().
    let n = 40usize;
    let edges: Vec<(u32, u32)> = (0..n as u32 - 1).map(|i| (i, i + 1)).collect();
    let g = Graph::<()>::from_unweighted_edges(n, &edges, false, false).unwrap();

    let mut solver_ref = PivotMds::<Layout2d<f64>, ()>::new(&g);
    assert_eq!(solver_ref.config().tile_nodes(), 256);
    let out_ref = solver_ref.generate().unwrap();

    let mut solver_tiled = PivotMds::<Layout2d<f64>, ()>::new(&g).with_tile_nodes(7);
    assert_eq!(solver_tiled.config().tile_nodes(), 7);
    let out_tiled = solver_tiled.generate().unwrap();

    for (&xr, &xt) in out_ref.x().iter().zip(out_tiled.x().iter()) {
        assert!((xr - xt).abs() < 1e-12);
    }
    for (&yr, &yt) in out_ref.y().iter().zip(out_tiled.y().iter()) {
        assert!((yr - yt).abs() < 1e-12);
    }

    // Invalid tile_nodes on PivotMds fails fast in generate().
    assert!(matches!(
        PivotMds::<Layout2d<f64>, ()>::new(&g)
            .with_tile_nodes(0)
            .generate(),
        Err(CoreError::InvalidInput(_))
    ));
}
