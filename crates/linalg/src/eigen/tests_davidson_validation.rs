use egraph_core::{CoreError, CsrGraph};

use crate::csr_matrix::symmetric_normalized_laplacian;
use crate::operator::FnOperator;

use super::tests_davidson::{BlockCountingOp, ExactShiftInvertOp, make_grid_unit};
use super::{
    GeneralizedDavidsonEigen, smallest_sym_laplacian_eigenpairs,
    smallest_sym_laplacian_eigenpairs_preconditioned,
};

#[test]
fn test_generalized_davidson_edge_cases_and_fail_fast_validation() {
    let empty = CsrGraph::<()>::from_unweighted_edges(0, &[], false, false).unwrap();
    let mut p0 = FnOperator::new(0, |_: &[f64], _: &mut [f64]| Ok(()));
    let r0 = smallest_sym_laplacian_eigenpairs_preconditioned(
        &empty,
        &mut p0,
        2,
        &GeneralizedDavidsonEigen::default(),
    )
    .unwrap();
    assert_eq!(r0.num_modes, 0);

    let single = CsrGraph::<()>::from_unweighted_edges(1, &[], false, false).unwrap();
    let mut p1 = FnOperator::new(1, |x: &[f64], y: &mut [f64]| {
        y.copy_from_slice(x);
        Ok(())
    });
    let r1 = smallest_sym_laplacian_eigenpairs_preconditioned(
        &single,
        &mut p1,
        2,
        &GeneralizedDavidsonEigen::default(),
    )
    .unwrap();
    assert_eq!(r1.num_modes, 0);

    let edgeless = CsrGraph::<()>::from_unweighted_edges(5, &[], false, false).unwrap();
    let mut p5 = FnOperator::new(5, |x: &[f64], y: &mut [f64]| {
        y.copy_from_slice(x);
        Ok(())
    });
    let r5 = smallest_sym_laplacian_eigenpairs_preconditioned(
        &edgeless,
        &mut p5,
        3,
        &GeneralizedDavidsonEigen::default(),
    )
    .unwrap();
    assert_eq!(r5.lambdas, vec![1.0, 1.0, 1.0]);

    // Zero-output preconditioner must fail fast with NumericalBreakdown.
    let g = make_grid_unit(3, 3, false);
    let mut zero_p = FnOperator::new(9, |_x: &[f64], y: &mut [f64]| {
        y.fill(0.0);
        Ok(())
    });
    assert!(matches!(
        smallest_sym_laplacian_eigenpairs_preconditioned(
            &g,
            &mut zero_p,
            2,
            &GeneralizedDavidsonEigen::default(),
        ),
        Err(CoreError::NumericalBreakdown(_))
    ));

    // Dimension mismatch and invalid config parameters fail fast.
    assert!(matches!(
        smallest_sym_laplacian_eigenpairs_preconditioned(
            &g,
            &mut p5,
            2,
            &GeneralizedDavidsonEigen::default(),
        ),
        Err(CoreError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        smallest_sym_laplacian_eigenpairs_preconditioned(
            &g,
            &mut zero_p,
            0,
            &GeneralizedDavidsonEigen::default(),
        ),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(
        GeneralizedDavidsonEigen::default()
            .with_tol(0.0)
            .validate()
            .is_err()
    );
    assert!(
        GeneralizedDavidsonEigen::default()
            .with_tol(f64::NAN)
            .validate()
            .is_err()
    );
    assert!(
        GeneralizedDavidsonEigen::default()
            .with_max_iters(0)
            .validate()
            .is_err()
    );
    assert!(
        GeneralizedDavidsonEigen::default()
            .with_block_size(Some(0))
            .validate()
            .is_err()
    );
    assert!(
        GeneralizedDavidsonEigen::default()
            .with_subspace_dim(Some(0))
            .validate()
            .is_err()
    );
    assert!(
        GeneralizedDavidsonEigen::default()
            .with_rel_scale_floor(0.0)
            .validate()
            .is_err()
    );

    // Non-unit deflate_unit must fail fast.
    let (l_sym, _) = symmetric_normalized_laplacian(&g);
    let mut l_ref = &l_sym;
    let mut id9 = FnOperator::new(9, |x: &[f64], y: &mut [f64]| {
        y.copy_from_slice(x);
        Ok(())
    });
    let non_unit = vec![2.0_f64; 9];
    assert!(matches!(
        GeneralizedDavidsonEigen::default().smallest_eigenpairs_preconditioned(
            &mut l_ref,
            &mut id9,
            2,
            Some(&non_unit),
        ),
        Err(CoreError::InvalidInput(_))
    ));

    // Tight subspace_dim == Some(k) still reserves >= k + 1 slots and converges.
    let (mut exact9, _) = ExactShiftInvertOp::from_graph(&g, 0.05);
    let tight_cfg = GeneralizedDavidsonEigen::new(1e-5, 40, 42)
        .with_subspace_dim(Some(2))
        .with_block_size(Some(1));
    let tight_res =
        smallest_sym_laplacian_eigenpairs_preconditioned(&g, &mut exact9, 2, &tight_cfg).unwrap();
    let ref9 = smallest_sym_laplacian_eigenpairs(&g, 2, 1e-8, 200, 42).unwrap();
    for m in 0..2 {
        assert!(
            (tight_res.lambdas[m] - ref9.lambdas[m]).abs() < 1e-5,
            "tight subspace mode {m}: {} vs {}",
            tight_res.lambdas[m],
            ref9.lambdas[m]
        );
    }

    // NaN-producing preconditioner on init or outer correction must fail fast with NonFiniteValue.
    let mut nan_init_p = FnOperator::new(9, |_x: &[f64], y: &mut [f64]| {
        y.fill(f64::NAN);
        Ok(())
    });
    assert!(matches!(
        smallest_sym_laplacian_eigenpairs_preconditioned(
            &g,
            &mut nan_init_p,
            2,
            &GeneralizedDavidsonEigen::default(),
        ),
        Err(CoreError::NonFiniteValue { .. })
    ));

    let mut call_idx = 0usize;
    let mut nan_later_p = FnOperator::new(9, move |x: &[f64], y: &mut [f64]| {
        call_idx += 1;
        if call_idx > 12 {
            y.fill(f64::NAN);
        } else {
            y.copy_from_slice(x);
        }
        Ok(())
    });
    assert!(matches!(
        smallest_sym_laplacian_eigenpairs_preconditioned(
            &g,
            &mut nan_later_p,
            2,
            &GeneralizedDavidsonEigen::new(1e-12, 20, 42).with_subspace_dim(Some(4)),
        ),
        Err(CoreError::NonFiniteValue { .. })
    ));

    // Large k >= 64 with subspace_dim: None must not collapse to expand_cap = 1.
    let n_large = 100usize;
    let k_large = 65usize;
    let mut diag_op = FnOperator::new(n_large, |x: &[f64], y: &mut [f64]| {
        for i in 0..x.len() {
            y[i] = ((i + 1) as f64) * x[i];
        }
        Ok(())
    });
    let diag_precond = FnOperator::new(n_large, |x: &[f64], y: &mut [f64]| {
        for i in 0..x.len() {
            y[i] = x[i] / ((i + 1) as f64 + 0.1);
        }
        Ok(())
    });
    let mut counting_pre = BlockCountingOp::new(diag_precond);
    let (evals_l, _, _) = GeneralizedDavidsonEigen::new(1e-5, 25, 42)
        .smallest_eigenpairs_preconditioned(&mut diag_op, &mut counting_pre, k_large, None)
        .unwrap();
    assert!(
        counting_pre.max_block_width >= 8,
        "large-k Davidson collapsed block width to {}",
        counting_pre.max_block_width
    );
    for (idx, &lam) in evals_l.iter().enumerate() {
        let expected = (idx + 1) as f64;
        assert!(
            (lam - expected).abs() < 1e-4,
            "large-k mode {idx}: got {lam}, expected {expected}"
        );
    }
}
