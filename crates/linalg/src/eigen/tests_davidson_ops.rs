use egraph_core::{CoreError, Graph};

use crate::csr_matrix::symmetric_normalized_laplacian;
use crate::operator::FnOperator;

use super::tests_davidson::{BlockCountingOp, ExactShiftInvertOp, make_grid_unit};
use super::{
    GeneralizedDavidsonEigen, canonicalize_eigenpair_signs,
    smallest_sym_laplacian_eigenpairs_preconditioned, smallest_sym_laplacian_eigenpairs_with_ops,
};

#[test]
fn test_canonicalize_eigenpair_signs_row_major_ties_and_errors() {
    // Row-major (num_nodes=4, num_modes=3):
    // mode 0: [-0.2, 0.5, -0.7, 0.1] -> i_max=2 (-0.7) => negate mode 0
    // mode 1: [0.3, -0.6, 0.6, 0.1]  -> tie at i=1 (-0.6) and i=2 (0.6); smallest i_max=1 (-0.6) => negate mode 1
    // mode 2: [0.0, 0.0, 0.0, 0.0]   -> zero column stays zero
    let mut vecs = vec![
        -0.2, 0.3, 0.0, // row 0
        0.5, -0.6, 0.0, // row 1
        -0.7, 0.6, 0.0, // row 2
        0.1, 0.1, 0.0, // row 3
    ];
    canonicalize_eigenpair_signs(&mut vecs, 4, 3).unwrap();
    let expected = vec![
        0.2, -0.3, 0.0, // row 0
        -0.5, 0.6, 0.0, // row 1
        0.7, -0.6, 0.0, // row 2
        -0.1, -0.1, 0.0, // row 3
    ];
    assert_eq!(vecs, expected);

    // Positive tie at smallest index stays positive.
    let mut pos_tie = vec![0.4, -0.4, 0.1];
    canonicalize_eigenpair_signs(&mut pos_tie, 3, 1).unwrap();
    assert_eq!(pos_tie, vec![0.4, -0.4, 0.1]);

    // Empty dimensions succeed cleanly.
    let mut empty = Vec::new();
    canonicalize_eigenpair_signs(&mut empty, 0, 3).unwrap();
    canonicalize_eigenpair_signs(&mut empty, 3, 0).unwrap();

    // Dimension mismatch and non-finite entries fail fast without mutating data.
    let mut wrong_len = vec![1.0, 2.0, 3.0];
    assert!(matches!(
        canonicalize_eigenpair_signs(&mut wrong_len, 2, 2),
        Err(CoreError::DimensionMismatch {
            expected: 4,
            actual: 3,
            ..
        })
    ));

    let mut with_nan = vec![-1.0, f64::NAN, 0.5, 0.2];
    assert!(matches!(
        canonicalize_eigenpair_signs(&mut with_nan, 2, 2),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(with_nan[0], -1.0);
}

#[test]
fn test_smallest_sym_laplacian_eigenpairs_with_ops_parity_and_signs() {
    let grid = make_grid_unit(8, 8, false);
    let n = grid.num_nodes();
    let (l_sym, inv_sqrt_deg) = symmetric_normalized_laplacian(&grid);
    let (exact_inv, _) = ExactShiftInvertOp::from_graph(&grid, 0.02);

    let mut op_count = BlockCountingOp::new(&l_sym);
    let mut pre_count = BlockCountingOp::new(exact_inv);
    let cfg = GeneralizedDavidsonEigen::new(1e-7, 40, 42).with_block_size(Some(6));

    let res_ops = smallest_sym_laplacian_eigenpairs_with_ops(
        &grid,
        &mut op_count,
        &mut pre_count,
        inv_sqrt_deg,
        4,
        &cfg,
    )
    .unwrap();
    assert!(op_count.max_block_width >= 4);
    assert!(pre_count.max_block_width >= 4);
    assert_eq!(res_ops.num_nodes, n);
    assert_eq!(res_ops.num_modes, 4);

    let (exact_inv_ref, _) = ExactShiftInvertOp::from_graph(&grid, 0.02);
    let mut pre_ref = exact_inv_ref;
    let res_ref =
        smallest_sym_laplacian_eigenpairs_preconditioned(&grid, &mut pre_ref, 4, &cfg).unwrap();

    assert_eq!(res_ops.lambdas, res_ref.lambdas);
    assert_eq!(res_ops.vectors, res_ref.vectors);
    assert_eq!(res_ops.inv_sqrt_deg, res_ref.inv_sqrt_deg);

    // Every mode must have its canonical max-abs entry strictly positive at smallest tie index.
    for m in 0..res_ops.num_modes {
        let mut max_abs = -1.0_f64;
        let mut i_max = 0usize;
        for i in 0..n {
            let av = res_ops.vectors[i * res_ops.num_modes + m].abs();
            if av > max_abs {
                max_abs = av;
                i_max = i;
            }
        }
        assert!(res_ops.vectors[i_max * res_ops.num_modes + m] > 0.0);
    }
}

#[test]
fn test_smallest_sym_laplacian_eigenpairs_with_ops_edge_cases_and_validation() {
    // n = 0
    let g0 = Graph::<()>::from_unweighted_edges(0, &[], false, false).unwrap();
    let mut op0 = FnOperator::new(0, |_: &[f64], _: &mut [f64]| Ok(()));
    let mut p0 = FnOperator::new(0, |_: &[f64], _: &mut [f64]| Ok(()));
    let r0 = smallest_sym_laplacian_eigenpairs_with_ops(
        &g0,
        &mut op0,
        &mut p0,
        Vec::new(),
        2,
        &GeneralizedDavidsonEigen::default(),
    )
    .unwrap();
    assert_eq!(r0.num_modes, 0);
    assert!(r0.lambdas.is_empty());
    assert!(r0.vectors.is_empty());

    // n = 1
    let g1 = Graph::<()>::from_unweighted_edges(1, &[], false, false).unwrap();
    let mut op1 = FnOperator::new(1, |x: &[f64], y: &mut [f64]| {
        y.copy_from_slice(x);
        Ok(())
    });
    let mut p1 = FnOperator::new(1, |x: &[f64], y: &mut [f64]| {
        y.copy_from_slice(x);
        Ok(())
    });
    let r1 = smallest_sym_laplacian_eigenpairs_with_ops(
        &g1,
        &mut op1,
        &mut p1,
        vec![0.0],
        3,
        &GeneralizedDavidsonEigen::default(),
    )
    .unwrap();
    assert_eq!(r1.num_modes, 0);

    // Edgeless graph (n = 5)
    let g5 = Graph::<()>::from_unweighted_edges(5, &[], false, false).unwrap();
    let mut op5 = FnOperator::new(5, |x: &[f64], y: &mut [f64]| {
        y.copy_from_slice(x);
        Ok(())
    });
    let mut p5 = FnOperator::new(5, |x: &[f64], y: &mut [f64]| {
        y.copy_from_slice(x);
        Ok(())
    });
    let r5 = smallest_sym_laplacian_eigenpairs_with_ops(
        &g5,
        &mut op5,
        &mut p5,
        vec![0.0; 5],
        3,
        &GeneralizedDavidsonEigen::default(),
    )
    .unwrap();
    assert_eq!(r5.lambdas, vec![1.0, 1.0, 1.0]);
    assert_eq!(r5.num_modes, 3);
    assert_eq!(r5.vectors[0], 1.0);
    assert_eq!(r5.vectors[4], 1.0);
    assert_eq!(r5.vectors[8], 1.0);

    // Dimension mismatches and invalid inputs fail fast.
    let g3 = make_grid_unit(1, 3, false);
    let (l3, isd3) = symmetric_normalized_laplacian(&g3);
    let mut l3_ref = &l3;
    let mut p3 = FnOperator::new(3, |x: &[f64], y: &mut [f64]| {
        y.copy_from_slice(x);
        Ok(())
    });

    // op dim mismatch
    assert!(matches!(
        smallest_sym_laplacian_eigenpairs_with_ops(
            &g3,
            &mut op5,
            &mut p3,
            isd3.clone(),
            2,
            &GeneralizedDavidsonEigen::default(),
        ),
        Err(CoreError::DimensionMismatch {
            expected: 3,
            actual: 5,
            ..
        })
    ));
    // precond dim mismatch
    assert!(matches!(
        smallest_sym_laplacian_eigenpairs_with_ops(
            &g3,
            &mut l3_ref,
            &mut p5,
            isd3.clone(),
            2,
            &GeneralizedDavidsonEigen::default(),
        ),
        Err(CoreError::DimensionMismatch {
            expected: 3,
            actual: 5,
            ..
        })
    ));
    // inv_sqrt_deg len mismatch
    assert!(matches!(
        smallest_sym_laplacian_eigenpairs_with_ops(
            &g3,
            &mut l3_ref,
            &mut p3,
            vec![1.0; 2],
            2,
            &GeneralizedDavidsonEigen::default(),
        ),
        Err(CoreError::DimensionMismatch {
            expected: 3,
            actual: 2,
            ..
        })
    ));
    // n_modes == 0
    assert!(matches!(
        smallest_sym_laplacian_eigenpairs_with_ops(
            &g3,
            &mut l3_ref,
            &mut p3,
            isd3,
            0,
            &GeneralizedDavidsonEigen::default(),
        ),
        Err(CoreError::InvalidInput(_))
    ));
}
