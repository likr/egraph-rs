use egraph_core::{CoreError, Graph};

use super::*;

#[test]
fn test_lanczos_config_defaults_validation_and_laplacian_shift() {
    let mut cfg = LanczosEigen::default();
    assert_eq!(cfg.tol().to_bits(), 1e-6_f64.to_bits());
    assert_eq!(cfg.max_iters(), 500);
    assert_eq!(cfg.subspace_dim(), None);
    assert_eq!(cfg.seed(), 42);
    assert_eq!(cfg.laplacian_shift().to_bits(), 2.5_f64.to_bits());
    cfg.validate().unwrap();

    // Invalid set_* rejects fail-fast and rolls back.
    assert!(matches!(cfg.set_tol(0.0), Err(CoreError::InvalidInput(_))));
    assert!(matches!(
        cfg.set_tol(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg.tol(), 1e-6);
    assert!(matches!(
        cfg.set_max_iters(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg.max_iters(), 500);
    assert!(matches!(
        cfg.set_subspace_dim(Some(0)),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg.subspace_dim(), None);
    assert!(matches!(
        cfg.set_laplacian_shift(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        cfg.set_laplacian_shift(f64::INFINITY),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg.laplacian_shift(), 2.5);

    cfg.set_laplacian_shift(3.0).unwrap();
    assert_eq!(cfg.laplacian_shift(), 3.0);

    // Path graph > 48 nodes triggers iterative Lanczos path using config.laplacian_shift.
    let n = 60usize;
    let edges: Vec<(u32, u32)> = (0..n as u32 - 1).map(|i| (i, i + 1)).collect();
    let g = Graph::<f64>::from_edges(n, &edges, None, false, false).unwrap();

    let res_default =
        smallest_sym_laplacian_eigenpairs_with_config(&g, 2, &LanczosEigen::default()).unwrap();
    let res_shifted = smallest_sym_laplacian_eigenpairs_with_config(
        &g,
        2,
        &LanczosEigen::default().with_laplacian_shift(3.0),
    )
    .unwrap();
    assert!(!res_default.used_dense_fallback);
    assert!(!res_shifted.used_dense_fallback);
    for (&a, &b) in res_default.lambdas.iter().zip(res_shifted.lambdas.iter()) {
        assert!((a - b).abs() < 1e-5);
    }
}
