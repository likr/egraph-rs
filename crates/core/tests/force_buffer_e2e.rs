//! Opaque-box E2E tests for `ForceBufferRef` and `ForceBufferMut` native SoA and
//! interleaved buffer views, length/shape validation, and zero-copy reborrowing.

use egraph_core::{CoreError, ForceBufferMut, ForceBufferRef};

fn accumulate_2d_bias(mut out: ForceBufferMut<'_>, bx: f64, by: f64) {
    let (x, y) = out.as_soa2d_mut().expect("expected Soa2d buffer");
    for v in x.iter_mut() {
        *v += bx;
    }
    for v in y.iter_mut() {
        *v += by;
    }
}

fn sum_ref_elements(buf: ForceBufferRef<'_>) -> f64 {
    match buf {
        ForceBufferRef::Soa2d { x, y } => x.iter().chain(y.iter()).sum(),
        ForceBufferRef::Soa3d { x, y, z } => x.iter().chain(y.iter()).chain(z.iter()).sum(),
        ForceBufferRef::Interleaved { values, .. } => values.iter().sum(),
        _ => unreachable!("unhandled ForceBufferRef variant"),
    }
}

#[test]
fn force_buffer_ref_variants_len_dims_and_copy() {
    let x2 = [1.0, 2.0, 3.0];
    let y2 = [4.0, 5.0, 6.0];
    let r2 = ForceBufferRef::Soa2d { x: &x2, y: &y2 };
    let r2_copy = r2;
    assert_eq!(r2.len(), 3);
    assert_eq!(r2.dims(), 2);
    assert!(!r2.is_empty());
    assert_eq!(r2_copy.as_soa2d(), Some((&x2[..], &y2[..])));
    r2.validate_len(3, "test::soa2d").unwrap();
    r2.validate_shape(3, 2, "test::soa2d").unwrap();

    let x3 = [1.0, 2.0];
    let y3 = [3.0, 4.0];
    let z3 = [5.0, 6.0];
    let r3 = ForceBufferRef::Soa3d {
        x: &x3,
        y: &y3,
        z: &z3,
    };
    assert_eq!(r3.len(), 2);
    assert_eq!(r3.dims(), 3);
    assert!(!r3.is_empty());
    assert!(r3.as_soa2d().is_none());
    r3.validate_len(2, "test::soa3d").unwrap();
    r3.validate_shape(2, 3, "test::soa3d").unwrap();

    let flat = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let rnd = ForceBufferRef::Interleaved {
        values: &flat,
        num_nodes: 2,
        dims: 4,
    };
    assert_eq!(rnd.len(), 2);
    assert_eq!(rnd.dims(), 4);
    assert!(!rnd.is_empty());
    assert!(rnd.as_soa2d().is_none());
    rnd.validate_len(2, "test::interleaved").unwrap();
    rnd.validate_shape(2, 4, "test::interleaved").unwrap();

    let empty_soa = ForceBufferRef::Soa2d { x: &[], y: &[] };
    assert!(empty_soa.is_empty());
    assert_eq!(empty_soa.len(), 0);
    assert_eq!(empty_soa.dims(), 2);
    empty_soa.validate_len(0, "test::empty_soa").unwrap();

    let empty_nd = ForceBufferRef::Interleaved {
        values: &[],
        num_nodes: 0,
        dims: 5,
    };
    assert!(empty_nd.is_empty());
    assert_eq!(empty_nd.dims(), 5);
    empty_nd.validate_len(0, "test::empty_nd").unwrap();
}

#[test]
fn force_buffer_mut_reborrow_as_ref_and_zero_fill() {
    let mut x = vec![1.5, -2.0, 3.0];
    let mut y = vec![0.5, 4.0, -1.0];
    let mut buf2 = ForceBufferMut::Soa2d {
        x: &mut x,
        y: &mut y,
    };
    assert_eq!(buf2.len(), 3);
    assert_eq!(buf2.dims(), 2);
    assert!(!buf2.is_empty());
    buf2.validate_len(3, "test::mut_soa2d").unwrap();
    buf2.validate_shape(3, 2, "test::mut_soa2d").unwrap();

    accumulate_2d_bias(buf2.reborrow(), 1.0, 2.0);
    accumulate_2d_bias(buf2.reborrow(), 0.5, -0.5);
    assert_eq!(
        buf2.as_soa2d(),
        Some((&[3.0, -0.5, 4.5][..], &[2.0, 5.5, 0.5][..]))
    );
    assert!((sum_ref_elements(buf2.as_ref()) - 15.0).abs() < 1e-12);

    buf2.zero_fill();
    assert_eq!(sum_ref_elements(buf2.as_ref()), 0.0);

    let mut x3 = vec![1.0, 2.0];
    let mut y3 = vec![3.0, 4.0];
    let mut z3 = vec![5.0, 6.0];
    let mut buf3 = ForceBufferMut::Soa3d {
        x: &mut x3,
        y: &mut y3,
        z: &mut z3,
    };
    assert_eq!(buf3.len(), 2);
    assert_eq!(buf3.dims(), 3);
    assert!(buf3.as_soa2d().is_none());
    assert!(buf3.as_soa2d_mut().is_none());
    assert!((sum_ref_elements(buf3.as_ref()) - 21.0).abs() < 1e-12);
    buf3.zero_fill();
    assert_eq!(sum_ref_elements(buf3.as_ref()), 0.0);

    let mut flat = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut buf_nd = ForceBufferMut::Interleaved {
        values: &mut flat,
        num_nodes: 2,
        dims: 3,
    };
    assert_eq!(buf_nd.len(), 2);
    assert_eq!(buf_nd.dims(), 3);
    buf_nd.validate_shape(2, 3, "test::mut_nd").unwrap();
    assert!((sum_ref_elements(buf_nd.as_ref()) - 21.0).abs() < 1e-12);
    buf_nd.zero_fill();
    assert_eq!(sum_ref_elements(buf_nd.as_ref()), 0.0);
}

#[test]
fn force_buffer_validation_rejects_mismatches_and_overflow() {
    let bad_soa2d_x = ForceBufferRef::Soa2d {
        x: &[0.0, 0.0],
        y: &[0.0, 0.0, 0.0],
    };
    assert!(matches!(
        bad_soa2d_x.validate_len(3, "ctx::soa2d_x"),
        Err(CoreError::DimensionMismatch {
            expected: 3,
            actual: 2,
            context: "ctx::soa2d_x"
        })
    ));

    let bad_soa2d_y = ForceBufferRef::Soa2d {
        x: &[0.0, 0.0, 0.0],
        y: &[0.0, 0.0],
    };
    assert!(matches!(
        bad_soa2d_y.validate_len(3, "ctx::soa2d_y"),
        Err(CoreError::DimensionMismatch {
            expected: 3,
            actual: 2,
            context: "ctx::soa2d_y"
        })
    ));

    let mut x3 = [0.0; 3];
    let mut y3 = [0.0; 3];
    let mut z3 = [0.0; 2];
    let bad_soa3d_z = ForceBufferMut::Soa3d {
        x: &mut x3,
        y: &mut y3,
        z: &mut z3,
    };
    assert!(matches!(
        bad_soa3d_z.validate_len(3, "ctx::soa3d_z"),
        Err(CoreError::DimensionMismatch {
            expected: 3,
            actual: 2,
            context: "ctx::soa3d_z"
        })
    ));

    let zero_dims = ForceBufferRef::Interleaved {
        values: &[],
        num_nodes: 0,
        dims: 0,
    };
    assert!(matches!(
        zero_dims.validate_len(0, "ctx::zero_dims"),
        Err(CoreError::DimensionMismatch {
            expected: 1,
            actual: 0,
            context: "ctx::zero_dims"
        })
    ));

    let node_mismatch = ForceBufferRef::Interleaved {
        values: &[0.0; 6],
        num_nodes: 2,
        dims: 3,
    };
    assert!(matches!(
        node_mismatch.validate_len(3, "ctx::node_mismatch"),
        Err(CoreError::DimensionMismatch {
            expected: 3,
            actual: 2,
            context: "ctx::node_mismatch"
        })
    ));

    let values_mismatch = ForceBufferRef::Interleaved {
        values: &[0.0; 5],
        num_nodes: 2,
        dims: 3,
    };
    assert!(matches!(
        values_mismatch.validate_len(2, "ctx::values_mismatch"),
        Err(CoreError::DimensionMismatch {
            expected: 6,
            actual: 5,
            context: "ctx::values_mismatch"
        })
    ));

    let overflow = ForceBufferRef::Interleaved {
        values: &[],
        num_nodes: usize::MAX,
        dims: 2,
    };
    assert!(matches!(
        overflow.validate_len(usize::MAX, "ctx::overflow"),
        Err(CoreError::DimensionMismatch {
            expected: usize::MAX,
            actual: 0,
            context: "ctx::overflow"
        })
    ));

    let shape_dims_mismatch = ForceBufferRef::Interleaved {
        values: &[0.0; 8],
        num_nodes: 2,
        dims: 4,
    };
    assert!(matches!(
        shape_dims_mismatch.validate_shape(2, 3, "ctx::shape_dims"),
        Err(CoreError::DimensionMismatch {
            expected: 3,
            actual: 4,
            context: "ctx::shape_dims"
        })
    ));
}
