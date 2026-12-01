//! Unit tests for `fCoSE` orthogonal Procrustes alignment and constraint enforcement.

use egraph_core::Graph;

use crate::compound::CompoundHierarchy;
use crate::fcose::constraints::FcoseConstraints;

use super::{
    adjust_post_cart_positions, apply_orthogonal_procrustes, apply_phase2_procrustes_and_enforce,
    orthogonal_factor_2x2,
};

#[test]
fn orthogonal_factor_recovers_rotation_and_handles_zero_matrix() {
    let eye = orthogonal_factor_2x2(0.0, 0.0, 0.0, 0.0);
    assert_eq!(eye, [[1.0, 0.0], [0.0, 1.0]]);

    let theta = 0.7_f64;
    let (s, c) = theta.sin_cos();
    let r = orthogonal_factor_2x2(c, -s, s, c);
    assert!((r[0][0] - c).abs() < 1e-12);
    assert!((r[0][1] + s).abs() < 1e-12);
    assert!((r[1][0] - s).abs() < 1e-12);
    assert!((r[1][1] - c).abs() < 1e-12);
}

#[test]
fn orthogonal_procrustes_aligns_simple_nodes_without_moving_compounds() {
    let target = [[0.0, 0.0], [10.0, 0.0]];
    let source = [[0.0, 0.0], [0.0, 10.0]];
    let simple_mask = [true, true, false];
    let mut x = [0.0, 0.0, 99.0];
    let mut y = [0.0, 10.0, -99.0];

    apply_orthogonal_procrustes(&target, &source, &simple_mask, &mut x, &mut y);
    assert!((x[0] - 0.0).abs() < 1e-12);
    assert!((y[0] - 0.0).abs() < 1e-12);
    assert!((x[1] - 10.0).abs() < 1e-12);
    assert!(y[1].abs() < 1e-12);
    assert_eq!(x[2], 99.0);
    assert_eq!(y[2], -99.0);
}

#[test]
fn phase2_and_post_cart_enforce_fixed_alignment_and_relative_gaps() {
    let g = Graph::<()>::from_unweighted_edges(4, &[(0, 1), (1, 2), (2, 3)], false, false).unwrap();
    let h = CompoundHierarchy::flat(&g);
    let constraints = FcoseConstraints::new()
        .add_fixed(0, 0.0, 0.0)
        .add_horizontal_alignment(&[0, 1])
        .add_relative_horizontal(1, 2, 25.0)
        .add_relative_vertical(2, 3, 15.0);
    let compiled = constraints.validate_and_compile(&h).unwrap();

    let mut x = [10.0, 5.0, 2.0, 3.0];
    let mut y = [20.0, 8.0, 10.0, 0.0];
    apply_phase2_procrustes_and_enforce(&h, &compiled, &mut x, &mut y).unwrap();

    assert!((x[0] - 0.0).abs() < 1e-12);
    assert!((y[0] - 0.0).abs() < 1e-12);
    assert!((y[1] - 0.0).abs() < 1e-12);
    assert!(x[2] - x[1] >= 25.0 - 1e-12);
    assert!(y[3] - y[2] >= 15.0 - 1e-12);

    let mut cand_x = [50.0, 10.0, 5.0, 0.0];
    let mut cand_y = [50.0, 40.0, 20.0, 0.0];
    let mut m_buf = vec![0.0; compiled.dag_h.num_meta.max(compiled.dag_v.num_meta)];
    adjust_post_cart_positions(&compiled, &mut cand_x, &mut cand_y, &mut m_buf);

    assert!((cand_x[0] - 0.0).abs() < 1e-12);
    assert!((cand_y[0] - 0.0).abs() < 1e-12);
    assert!((cand_y[1] - 0.0).abs() < 1e-12);
    assert!(cand_x[2] - cand_x[1] >= 25.0 - 1e-12);
    assert!(cand_y[3] - cand_y[2] >= 15.0 - 1e-12);
}
