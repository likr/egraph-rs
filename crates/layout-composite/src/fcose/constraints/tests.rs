//! Unit tests for `FcoseConstraints` builders, accessors, and DAG compilation.

use egraph_core::Graph;

use crate::compound::CompoundHierarchy;

use super::FcoseConstraints;

#[test]
fn builders_accessors_and_empty_check() {
    let empty = FcoseConstraints::<f64>::default();
    assert!(empty.is_empty());

    let c = FcoseConstraints::new()
        .with_fixed(&[(0, 1.0, 2.0)])
        .with_horizontal_alignments(&[vec![0, 1]])
        .with_vertical_alignments(&[vec![1, 2]])
        .with_relative_horizontal(&[(0, 2, 10.0)])
        .with_relative_vertical(&[(0, 3, 20.0)]);

    assert!(!c.is_empty());
    assert_eq!(c.fixed(), &[(0, 1.0, 2.0)]);
    assert_eq!(c.horizontal_alignments(), &[vec![0, 1]]);
    assert_eq!(c.vertical_alignments(), &[vec![1, 2]]);
    assert_eq!(c.relative_horizontal(), &[(0, 2, 10.0)]);
    assert_eq!(c.relative_vertical(), &[(0, 3, 20.0)]);
}

#[test]
fn compile_deduplicates_duplicate_fixed_and_tightens_parallel_relative_edges() {
    let g = Graph::<()>::from_unweighted_edges(4, &[(0, 1), (1, 2), (2, 3)], false, false).unwrap();
    let h = CompoundHierarchy::flat(&g);
    let c = FcoseConstraints::new()
        .add_fixed(0, 5.0, 6.0)
        .add_fixed(0, 5.0, 6.0)
        .add_relative_horizontal(1, 2, 10.0)
        .add_relative_horizontal(1, 2, 35.0);

    let compiled = c.validate_and_compile(&h).unwrap();
    assert_eq!(compiled.fixed, vec![(0, 5.0, 6.0)]);
    assert!(compiled.is_fixed[0]);
    assert_eq!(compiled.dag_h.succs[1], vec![(2, 35.0)]);
}
