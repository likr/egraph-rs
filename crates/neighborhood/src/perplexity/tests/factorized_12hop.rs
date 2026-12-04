use egraph_core::{CoreError, Graph};

use super::super::*;
use crate::knn::{Sparse12HopPairs, TwoHopSamplingMode, extract_sparse_1hop_2hop_pairs_with_mode};

fn assert_probs_close(a: &SparseProbabilities, b: &SparseProbabilities, tol: f64) {
    assert_eq!(a.num_nodes(), b.num_nodes());
    assert_eq!(a.indptr(), b.indptr());
    assert_eq!(a.indices(), b.indices());
    for (&va, &vb) in a.values().iter().zip(b.values().iter()) {
        assert!(
            (va - vb).abs() <= tol,
            "probability mismatch: {va} vs {vb} (diff = {})",
            (va - vb).abs()
        );
    }
    for u in 0..a.num_nodes() {
        let (cols, vals) = a.row(u);
        assert!(cols.windows(2).all(|w| w[0] < w[1]));
        for (&v, &p_uv) in cols.iter().zip(vals.iter()) {
            assert!(p_uv.is_finite() && p_uv > 0.0);
            let (rcols, rvals) = a.row(v as usize);
            let pos = rcols.binary_search(&(u as u32)).unwrap();
            assert_eq!(p_uv.to_bits(), rvals[pos].to_bits());
        }
    }
}

fn make_test_graphs() -> Vec<(Graph<f64>, bool)> {
    // 1. Connected asymmetric hub + chain + triangle
    let mut e1: Vec<(u32, u32)> = (1..=8).map(|v| (0, v)).collect();
    e1.extend([(8, 9), (9, 10), (10, 11), (1, 2), (2, 3), (4, 5)]);
    let g1 = Graph::<f64>::from_edges(12, &e1, None, false, false).unwrap();

    // 2. Disconnected multi-component graph with zero isolated nodes
    let g2 = Graph::<f64>::from_edges(
        8,
        &[(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7), (4, 7)],
        None,
        false,
        false,
    )
    .unwrap();

    // 3. Disconnected graph with middle and trailing isolated nodes
    let g3 = Graph::<f64>::from_edges(
        9,
        &[(0, 1), (1, 2), (2, 0), (4, 5), (5, 6)],
        None,
        false,
        false,
    )
    .unwrap();

    // 4. Larger grid-like graph with hubs so 2-hop degrees exceed coarse caps
    let mut e4 = Vec::new();
    for r in 0..5u32 {
        for c in 0..6u32 {
            let u = r * 6 + c;
            if c + 1 < 6 {
                e4.push((u, u + 1));
            }
            if r + 1 < 5 {
                e4.push((u, u + 6));
            }
        }
    }
    for v in 2..25u32 {
        if v != 6 {
            e4.push((0, v));
        }
    }
    let g4 = Graph::<f64>::from_edges(30, &e4, None, false, false).unwrap();

    vec![(g1, false), (g2, false), (g3, true), (g4, false)]
}

#[test]
fn test_factorized_12hop_matches_build_capped_rn_across_params_and_topologies() {
    for (g, has_isolated) in make_test_graphs() {
        let n = g.num_nodes();
        for &w2 in &[0.0, 0.25, 0.5, 1.0] {
            for &beta in &[0.0, 0.5, 1.0] {
                for &cap in &[0usize, 4, 16] {
                    let sp = extract_sparse_1hop_2hop_pairs_with_mode(
                        &g,
                        cap,
                        TwoHopSamplingMode::TwoStepRandomWalk,
                        None,
                        42,
                    )
                    .unwrap();

                    let ref_probs = graph_12hop_row_normalized_probabilities_with_options(
                        &g,
                        w2,
                        Some(cap),
                        beta,
                        TwoHopSamplingMode::TwoStepRandomWalk,
                        None,
                        42,
                    )
                    .unwrap();

                    let aff = RowNormalized12HopAffinities::build(n, sp.clone(), w2, beta).unwrap();
                    assert!(aff.coarse_2hop_len().is_none());
                    assert!(aff.coarse_row_scale().is_empty());
                    assert_eq!(aff.deg_scale().is_empty(), beta == 0.0);
                    assert!(aff.to_coarse_sparse_probabilities().unwrap().is_none());

                    let expanded = aff.to_sparse_probabilities().unwrap();
                    assert_probs_close(&expanded, &ref_probs, 1e-13);

                    if !has_isolated {
                        let sum: f64 = expanded.values().iter().sum();
                        assert!(
                            (sum - 1.0).abs() < 1e-12,
                            "expected sum=1.0 on non-isolated graph, got {sum}"
                        );
                    }

                    // Also verify build_with_coarse_cap produces the exact same full probabilities.
                    let aff_split = RowNormalized12HopAffinities::build_with_coarse_cap(
                        n,
                        sp,
                        w2,
                        beta,
                        cap.min(3),
                    )
                    .unwrap();
                    let expanded_split = aff_split.to_sparse_probabilities().unwrap();
                    assert_probs_close(&expanded_split, &ref_probs, 1e-13);
                }
            }
        }
    }
}

#[test]
fn test_factorized_12hop_from_graph_empty_singleton_and_uncapped() {
    let empty = Graph::<()>::from_unweighted_edges(0, &[], false, false).unwrap();
    let aff_e = RowNormalized12HopAffinities::from_graph_with_options(
        &empty,
        0.5,
        Some(16),
        0.0,
        TwoHopSamplingMode::TwoStepRandomWalk,
        None,
        Some(4),
        42,
    )
    .unwrap();
    assert_eq!(aff_e.num_nodes(), 0);
    assert_eq!(aff_e.to_sparse_probabilities().unwrap().nnz(), 0);
    assert_eq!(
        aff_e
            .to_coarse_sparse_probabilities()
            .unwrap()
            .unwrap()
            .nnz(),
        0
    );

    let single = Graph::<()>::from_unweighted_edges(1, &[], false, false).unwrap();
    let aff_s = RowNormalized12HopAffinities::from_graph_with_options(
        &single,
        0.5,
        None,
        0.5,
        TwoHopSamplingMode::TwoStepRandomWalk,
        None,
        None,
        42,
    )
    .unwrap();
    assert_eq!(aff_s.num_nodes(), 1);
    assert_eq!(aff_s.deg_scale(), &[1.0]);
    assert_eq!(aff_s.row_scale(), &[0.0]);
    assert_eq!(aff_s.to_sparse_probabilities().unwrap().nnz(), 0);

    // Uncapped from_graph_with_options matches graph_12hop_row_normalized_probabilities(..., None)
    let mut edges: Vec<(u32, u32)> = (1..=6).map(|v| (0, v)).collect();
    edges.extend([(6, 7), (7, 8), (8, 9), (1, 2)]);
    let g = Graph::<()>::from_unweighted_edges(10, &edges, false, false).unwrap();
    let aff_u = RowNormalized12HopAffinities::from_graph_with_options(
        &g,
        0.4,
        None,
        0.35,
        TwoHopSamplingMode::TwoStepRandomWalk,
        None,
        None,
        42,
    )
    .unwrap();
    let ref_u = graph_12hop_row_normalized_probabilities_with_degree_decay(&g, 0.4, None, 0.35, 42)
        .unwrap();
    assert_probs_close(&aff_u.to_sparse_probabilities().unwrap(), &ref_u, 1e-13);
}

#[test]
fn test_factorized_12hop_coarse_to_fine_partition_invariants() {
    // Star-plus-grid with high 2-hop degree so coarse_cap < fine_cap exercises actual splitting.
    let n = 40usize;
    let mut edges: Vec<(u32, u32)> = (1..=25u32).map(|v| (0, v)).collect();
    for u in 1..39u32 {
        edges.push((u, u + 1));
    }
    edges.push((1, 10));
    edges.push((5, 20));
    edges.push((15, 30));
    let g = Graph::<()>::from_unweighted_edges(n, &edges, false, false).unwrap();

    let sp = extract_sparse_1hop_2hop_pairs_with_mode(
        &g,
        32,
        TwoHopSamplingMode::TwoStepRandomWalk,
        None,
        42,
    )
    .unwrap();

    // 1. Deterministic coarse cap < fine cap (coarse_cap = 4)
    let coarse_cap = 4usize;
    let aff1 =
        RowNormalized12HopAffinities::build_with_coarse_cap(n, sp.clone(), 0.5, 0.3, coarse_cap)
            .unwrap();
    let aff2 =
        RowNormalized12HopAffinities::build_with_coarse_cap(n, sp.clone(), 0.5, 0.3, coarse_cap)
            .unwrap();
    assert_eq!(aff1, aff2);

    let k = aff1.coarse_2hop_len().unwrap();
    assert!(k > 0 && k < aff1.num_undirected_2hop());
    assert_eq!(aff1.coarse_row_scale().len(), n);

    // Check sortedness within both [0..k] and [k..] and per-node degree <= coarse_cap.
    let mut deg2_coarse = vec![0usize; n];
    for i in 0..k {
        let (u, v) = (aff1.u2()[i], aff1.v2()[i]);
        assert!(u < v);
        deg2_coarse[u as usize] += 1;
        deg2_coarse[v as usize] += 1;
        if i > 0 {
            assert!((aff1.u2()[i - 1], aff1.v2()[i - 1]) < (u, v));
        }
    }
    for (u, &d) in deg2_coarse.iter().enumerate() {
        assert!(
            d <= coarse_cap,
            "node {u} exceeded coarse_max_2hop_per_node={coarse_cap}: got {d}"
        );
    }
    for i in (k + 1)..aff1.num_undirected_2hop() {
        assert!(
            (aff1.u2()[i - 1], aff1.v2()[i - 1]) < (aff1.u2()[i], aff1.v2()[i]),
            "fine residual not strictly sorted at {i}"
        );
    }

    // Coarse probabilities sum to 1.0 and match building from a Sparse12HopPairs holding the coarse subset.
    let p_coarse = aff1.to_coarse_sparse_probabilities().unwrap().unwrap();
    let coarse_sum: f64 = p_coarse.values().iter().sum();
    assert!((coarse_sum - 1.0).abs() < 1e-12);
    let coarse_sp = Sparse12HopPairs::from_pairs(
        aff1.u1().to_vec(),
        aff1.v1().to_vec(),
        aff1.u2()[..k].to_vec(),
        aff1.v2()[..k].to_vec(),
    )
    .unwrap();
    let ref_coarse = RowNormalized12HopAffinities::build(n, coarse_sp, 0.5, 0.3)
        .unwrap()
        .to_sparse_probabilities()
        .unwrap();
    assert_probs_close(&p_coarse, &ref_coarse, 1e-14);

    // 2. coarse_cap >= max deg2 keeps all 2-hop pairs in coarse.
    let aff_large =
        RowNormalized12HopAffinities::build_with_coarse_cap(n, sp.clone(), 0.5, 0.3, 10_000)
            .unwrap();
    assert_eq!(
        aff_large.coarse_2hop_len(),
        Some(aff_large.num_undirected_2hop())
    );
    assert_probs_close(
        &aff_large.to_coarse_sparse_probabilities().unwrap().unwrap(),
        &aff_large.to_sparse_probabilities().unwrap(),
        1e-14,
    );

    // 3. coarse_cap == 0 handles 1-hop-only coarse stage cleanly while keeping full fine 2-hop.
    let aff_zero = RowNormalized12HopAffinities::build_with_coarse_cap(n, sp, 0.5, 0.3, 0).unwrap();
    assert_eq!(aff_zero.coarse_2hop_len(), Some(0));
    let p_zero_coarse = aff_zero.to_coarse_sparse_probabilities().unwrap().unwrap();
    let p_1hop_ref =
        graph_12hop_row_normalized_probabilities_with_degree_decay(&g, 0.0, None, 0.3, 42).unwrap();
    assert_probs_close(&p_zero_coarse, &p_1hop_ref, 1e-13);
    assert_probs_close(
        &aff_zero.to_sparse_probabilities().unwrap(),
        &aff1.to_sparse_probabilities().unwrap(),
        1e-13,
    );
}

#[test]
fn test_factorized_12hop_validation_and_symmetrize_regressions() {
    let valid_sp = Sparse12HopPairs::from_pairs(vec![0, 1], vec![1, 2], vec![0], vec![2]).unwrap();
    assert!(matches!(
        RowNormalized12HopAffinities::build(3, valid_sp.clone(), -0.1, 0.0),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        RowNormalized12HopAffinities::build(3, valid_sp.clone(), f64::NAN, 0.0),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        RowNormalized12HopAffinities::build(3, valid_sp.clone(), 0.5, -0.1),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        RowNormalized12HopAffinities::build(3, valid_sp.clone(), 0.5, f64::INFINITY),
        Err(CoreError::NonFiniteValue { .. })
    ));
    // Trailing isolated node (num_nodes = 5 > max vertex 2): sum(P) = 3 / 5.
    let aff_iso = RowNormalized12HopAffinities::build(5, valid_sp, 0.5, 0.0).unwrap();
    let p_iso = aff_iso.to_sparse_probabilities().unwrap();
    assert_eq!(p_iso.num_nodes(), 5);
    assert!((p_iso.values().iter().sum::<f64>() - 0.6).abs() < 1e-13);

    // Out-of-bounds, unsorted, u >= v, and 1-hop/2-hop overlap errors
    let oob_sp = Sparse12HopPairs::from_pairs(vec![0], vec![3], vec![], vec![]).unwrap();
    assert!(RowNormalized12HopAffinities::build(3, oob_sp, 0.5, 0.0).is_err());

    let bad_order = Sparse12HopPairs::from_pairs(vec![1, 0], vec![2, 1], vec![], vec![]).unwrap();
    assert!(RowNormalized12HopAffinities::build(3, bad_order, 0.5, 0.0).is_err());

    let bad_self = Sparse12HopPairs::from_pairs(vec![1], vec![1], vec![], vec![]).unwrap();
    assert!(RowNormalized12HopAffinities::build(3, bad_self, 0.5, 0.0).is_err());

    let overlap = Sparse12HopPairs::from_pairs(vec![0], vec![1], vec![0], vec![1]).unwrap();
    assert!(RowNormalized12HopAffinities::build(3, overlap, 0.5, 0.0).is_err());

    // Symmetrize regression: directed asymmetric CSR with self-loops, duplicates, zero weights,
    // and multi-row coalescing.
    let indptr = vec![0, 4, 6, 7, 7];
    let indices = vec![0, 2, 1, 2, 0, 2, 1];
    let weights = vec![10.0, 1.0, 3.0, 1.0, 0.0, 2.0, 4.0];
    let sym = symmetrize_row_normalized(4, &indptr, &indices, &weights).unwrap();
    // Row 0 effective: (1, 3.0), (2, 2.0) => a_tilde(0->1)=0.6, a_tilde(0->2)=0.4
    // Row 1 effective: (2, 2.0) => a_tilde(1->2)=1.0
    // Row 2 effective: (1, 4.0) => a_tilde(2->1)=1.0
    // Row 3 isolated => empty
    // Symmetrized / (2 * 4): (0,1)=0.6/8=0.075, (0,2)=0.4/8=0.05, (1,2)=2.0/8=0.25
    assert_eq!(sym.row(0).0, &[1, 2]);
    assert!((sym.row(0).1[0] - 0.075).abs() < 1e-14);
    assert!((sym.row(0).1[1] - 0.05).abs() < 1e-14);
    assert_eq!(sym.row(1).0, &[0, 2]);
    assert!((sym.row(1).1[0] - 0.075).abs() < 1e-14);
    assert!((sym.row(1).1[1] - 0.25).abs() < 1e-14);
    assert_eq!(sym.row(2).0, &[0, 1]);
    assert!((sym.row(2).1[0] - 0.05).abs() < 1e-14);
    assert!((sym.row(2).1[1] - 0.25).abs() < 1e-14);
    assert_eq!(sym.row(3), (&[][..], &[][..]));
    assert!((sym.values().iter().sum::<f64>() - 0.75).abs() < 1e-13);

    // All-zero weights yield empty SparseProbabilities cleanly.
    let zero_sym = symmetrize_row_normalized(3, &[0, 1, 2, 2], &[1, 0], &[0.0, 0.0]).unwrap();
    assert!(zero_sym.is_empty());
}
