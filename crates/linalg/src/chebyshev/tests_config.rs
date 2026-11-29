use egraph_core::{CoreError, Graph};

use crate::csr_matrix::{shifted_normalized_laplacian, symmetric_normalized_laplacian};

use super::*;

#[test]
fn test_chebyshev_dog_config_defaults_validation_and_kernel_accessor() {
    let mut cfg = ChebyshevDogConfig::default();
    assert_eq!(cfg.t1(), None);
    assert_eq!(cfg.t2(), None);
    assert_eq!(cfg.alpha(), None);
    assert_eq!(cfg.beta_floor(), None);
    assert_eq!(cfg.degree(), None);
    assert_eq!(cfg.n_landmarks(), 64);
    assert_eq!(cfg.min_degree(), 2);
    assert_eq!(cfg.jl_dim(), 64);
    assert_eq!(cfg.eps_psd().to_bits(), 1e-4_f64.to_bits());
    assert_eq!(cfg.lambda_max().to_bits(), 2.0_f64.to_bits());
    assert_eq!(cfg.seed(), 42);
    assert_eq!(cfg.tail_l1_tol().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(cfg.tile_cols(), 16);
    cfg.validate().unwrap();

    // Invalid set_* rejects fail-fast and rolls back.
    assert!(matches!(
        cfg.set_t1(Some(0.0)),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg.t1(), None);
    assert!(matches!(
        cfg.set_t2(Some(-1.0)),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg.t2(), None);
    assert!(matches!(
        cfg.set_alpha(Some(-0.1)),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg.alpha(), None);
    assert!(matches!(
        cfg.set_beta_floor(Some(1.0)),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg.beta_floor(), None);
    assert!(matches!(
        cfg.set_degree(Some(0)),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg.degree(), None);
    assert!(matches!(
        cfg.set_n_landmarks(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg.n_landmarks(), 64);
    assert!(matches!(cfg.set_jl_dim(0), Err(CoreError::InvalidInput(_))));
    assert_eq!(cfg.jl_dim(), 64);
    assert!(matches!(
        cfg.set_eps_psd(-1e-6),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg.eps_psd(), 1e-4);
    assert!(matches!(
        cfg.set_lambda_max(0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg.lambda_max(), 2.0);
    assert!(matches!(
        cfg.set_tail_l1_tol(-1.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg.tail_l1_tol(), 1e-12);
    assert!(matches!(
        cfg.set_tile_cols(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(cfg.tile_cols(), 16);

    let g =
        Graph::<f64>::from_edges(5, &[(0, 1), (1, 2), (2, 3), (3, 4)], None, false, false).unwrap();
    let cfg_custom = ChebyshevDogConfig::new()
        .with_n_landmarks(3)
        .with_jl_dim(8)
        .with_tile_cols(20)
        .with_tail_l1_tol(1e-10);
    let kernel = ChebyshevDogKernel::build(&g, &cfg_custom).unwrap();
    assert_eq!(kernel.config(), &cfg_custom);
}

#[test]
fn test_chebyshev_workspace_large_tile_cols_and_validation() {
    let mut ws = ChebyshevWorkspace::default();
    assert_eq!(ws.tail_l1_tol().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(ws.tile_cols(), 16);
    ws.validate().unwrap();

    assert!(matches!(
        ws.set_tail_l1_tol(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(ws.tail_l1_tol(), 1e-12);
    assert!(matches!(
        ws.set_tile_cols(0),
        Err(CoreError::InvalidInput(_))
    ));
    assert_eq!(ws.tile_cols(), 16);

    // tile_cols > 16 matches tile_cols == 16 numerically and reuses tail buffers without growth.
    let g = Graph::<f64>::from_edges(
        10,
        &[
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 8),
            (8, 9),
            (0, 9),
        ],
        None,
        false,
        false,
    )
    .unwrap();
    let (l_sym, _) = symmetric_normalized_laplacian(&g);
    let l_tilde = shifted_normalized_laplacian(&l_sym, 2.0).unwrap();
    let coeffs = compute_chebyshev_bandpass_coefficients(&[(1.0, 2.5)], 2.0, 24).unwrap();

    let ncols = 23usize;
    let mut v = vec![0.0_f64; 10 * ncols];
    for r in 0..10 {
        for c in 0..ncols {
            v[r * ncols + c] = ((r * 3 + c * 7) as f64 * 0.19).sin();
        }
    }
    let mut out_ref = vec![0.0_f64; 10 * ncols];
    ws.apply_batch(&l_tilde, &coeffs, &v, &mut out_ref, ncols)
        .unwrap();

    let mut ws_wide = ChebyshevWorkspace::new().with_tile_cols(24);
    let mut out_wide = vec![0.0_f64; 10 * ncols];
    ws_wide
        .apply_batch(&l_tilde, &coeffs, &v, &mut out_wide, ncols)
        .unwrap();
    let acc_cap = ws_wide.tail_acc.capacity();
    let nxt_cap = ws_wide.tail_nxt.capacity();
    assert!(acc_cap >= ncols && nxt_cap >= ncols);

    ws_wide
        .apply_batch(&l_tilde, &coeffs, &v, &mut out_wide, ncols)
        .unwrap();
    assert_eq!(ws_wide.tail_acc.capacity(), acc_cap);
    assert_eq!(ws_wide.tail_nxt.capacity(), nxt_cap);

    for (&a, &b) in out_ref.iter().zip(out_wide.iter()) {
        assert!((a - b).abs() < 1e-12);
    }
}
