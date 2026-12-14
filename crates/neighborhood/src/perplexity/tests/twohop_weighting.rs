use egraph_core::{CoreError, Graph};

use super::super::*;
use crate::knn::TwoHopSamplingMode;
use crate::perplexity::factorized_12hop_csr::extract_factorized_pairs_with_weighting;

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
}

fn reference_weighted_sym_probs(aff: &RowNormalized12HopAffinities) -> SparseProbabilities {
    let n = aff.num_nodes();
    let u1 = aff.u1();
    let v1 = aff.v1();
    let u2 = aff.u2();
    let v2 = aff.v2();
    let w2h = aff.weights_2hop().unwrap();
    let w2 = aff.w2();
    let beta = aff.degree_beta();
    let mut deg1 = vec![0usize; n];
    for (&u, &v) in u1.iter().zip(v1.iter()) {
        deg1[u as usize] += 1;
        deg1[v as usize] += 1;
    }
    let mut rows: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];
    for (&u, &v) in u1.iter().zip(v1.iter()) {
        let s = if beta == 0.0 {
            1.0
        } else {
            ((deg1[u as usize].max(1) * deg1[v as usize].max(1)) as f64).powf(-beta)
        };
        rows[u as usize].push((v, s));
        rows[v as usize].push((u, s));
    }
    for ((&u, &v), &w_emp) in u2.iter().zip(v2.iter()).zip(w2h.iter()) {
        let s = w2
            * (w_emp as f64)
            * if beta == 0.0 {
                1.0
            } else {
                ((deg1[u as usize].max(1) * deg1[v as usize].max(1)) as f64).powf(-beta)
            };
        rows[u as usize].push((v, s));
        rows[v as usize].push((u, s));
    }
    let mut indptr = vec![0u32];
    let mut indices = Vec::new();
    let mut weights = Vec::new();
    for row in rows {
        for (v, w) in row {
            indices.push(v);
            weights.push(w);
        }
        indptr.push(indices.len() as u32);
    }
    symmetrize_row_normalized(n, &indptr, &indices, &weights).unwrap()
}

#[test]
fn test_twohop_weighting_config_validation_and_factorizability() {
    assert_eq!(TwoHopWeightingMode::default(), TwoHopWeightingMode::Uniform);
    assert_eq!(
        TwoHopScoringMode::default(),
        TwoHopScoringMode::UnnormalizedLogDegree
    );

    let cfg_emp = RowNormalized12HopConfig::new()
        .with_twohop_weighting(TwoHopWeightingMode::EmpiricalRandomWalk);
    assert!(cfg_emp.validate().is_ok());
    assert!(cfg_emp.is_factorizable());

    let cfg_unif = RowNormalized12HopConfig::new();
    assert!(cfg_unif.is_factorizable());

    // DegreeOrderedHubSuppressed + EmpiricalRandomWalk is rejected when max_2hop_per_node.is_some(),
    // and accepted when max_2hop_per_node.is_none() (uncapped exact RA).
    let bad = RowNormalized12HopConfig::new()
        .with_twohop_weighting(TwoHopWeightingMode::EmpiricalRandomWalk)
        .with_sampling_mode(TwoHopSamplingMode::DegreeOrderedHubSuppressed)
        .with_max_2hop_per_node(Some(16));
    assert!(matches!(bad.validate(), Err(CoreError::InvalidInput(_))));

    let uncapped = bad.clone().with_max_2hop_per_node(None);
    assert!(uncapped.validate().is_ok());
    assert!(uncapped.is_factorizable());

    // Non-factorizable checks
    assert!(!cfg_emp.clone().with_deg_decay(0.1).is_factorizable());
    assert!(
        !cfg_emp
            .clone()
            .with_onehop_weighting(OneHopWeightingMode::EndpointSymNorm { exp: 0.5 })
            .is_factorizable()
    );
    assert!(
        !cfg_emp
            .clone()
            .with_twohop_scoring(TwoHopScoringMode::AdamicAdar)
            .is_factorizable()
    );
    assert!(!cfg_emp.with_use_2hop_path_scores(true).is_factorizable());
}

#[test]
fn test_uniform_zero_allocation_and_empirical_factorized_vs_csr_consistency() {
    // Graph combining multi-bridge diamonds, hub + chain, and high-2hop grid region.
    let n = 36usize;
    let mut edges = Vec::new();
    for b in 1..=5u32 {
        edges.push((0, b));
        edges.push((b, 6));
    }
    for r in 0..4u32 {
        for c in 0..6u32 {
            let u = 7 + r * 6 + c;
            if c + 1 < 6 {
                edges.push((u, u + 1));
            }
            if r + 1 < 4 {
                edges.push((u, u + 6));
            }
        }
    }
    edges.extend([
        (6, 7),
        (0, 10),
        (0, 20),
        (31, 32),
        (32, 33),
        (33, 34),
        (34, 35),
    ]);
    let g = Graph::<()>::from_unweighted_edges(n, &edges, false, false).unwrap();

    // 1. Uniform: weights_2hop() MUST be None (0 extra bytes).
    let cfg_unif = RowNormalized12HopConfig::new()
        .with_max_2hop_per_node(Some(8))
        .with_coarse_max_2hop_per_node(Some(3));
    let aff_unif = RowNormalized12HopAffinities::from_graph_with_config(&g, &cfg_unif).unwrap();
    assert!(aff_unif.weights_2hop().is_none());

    // 2. EmpiricalRandomWalk across uncapped & capped, beta in {0.0, 0.35}, and Hop2Budget.
    for &cap in &[None, Some(6usize), Some(32usize), Some(0usize)] {
        for &beta in &[0.0, 0.35] {
            for &budget in &[
                Hop2Budget::Uncapped,
                Hop2Budget::Capped { alpha: 0.35 },
                Hop2Budget::Pure { alpha: 0.4 },
            ] {
                let cfg = RowNormalized12HopConfig::new()
                    .with_w2(0.5)
                    .with_max_2hop_per_node(cap)
                    .with_degree_beta(beta)
                    .with_hop2_budget(budget)
                    .with_twohop_weighting(TwoHopWeightingMode::EmpiricalRandomWalk)
                    .with_seed(42);
                let aff = RowNormalized12HopAffinities::from_graph_with_config(&g, &cfg).unwrap();
                let w2h = aff
                    .weights_2hop()
                    .expect("EmpiricalRandomWalk must populate weights_2hop");
                assert_eq!(w2h.len(), aff.num_undirected_2hop());
                assert!(w2h.iter().all(|&w| w.is_finite() && w > 0.0));

                let p_fact = aff.to_sparse_probabilities().unwrap();
                let p_builder = build_row_normalized_12hop_probabilities(&g, &cfg).unwrap();
                assert_probs_close(&p_fact, &p_builder, 1e-13);

                let total: f64 = p_fact.values().iter().sum();
                assert!(
                    (total - 1.0).abs() < 1e-12,
                    "mass mismatch cap={cap:?} beta={beta} budget={budget:?}: {total}"
                );

                if matches!(budget, Hop2Budget::Uncapped) && cap != Some(0) {
                    let ref_p = reference_weighted_sym_probs(&aff);
                    assert_probs_close(&p_fact, &ref_p, 1e-13);
                }
            }
        }
    }

    // 3. Non-factorizable EmpiricalRandomWalk (with deg_decay + EndpointSymNorm + path scores)
    let cfg_nonfact = RowNormalized12HopConfig::new()
        .with_w2(0.4)
        .with_max_2hop_per_node(Some(8))
        .with_deg_decay(0.2)
        .with_onehop_weighting(OneHopWeightingMode::EndpointSymNorm { exp: 0.3 })
        .with_twohop_scoring(TwoHopScoringMode::AdamicAdar)
        .with_use_2hop_path_scores(true)
        .with_twohop_weighting(TwoHopWeightingMode::EmpiricalRandomWalk)
        .with_hop2_budget(Hop2Budget::Capped { alpha: 0.4 });
    assert!(!cfg_nonfact.is_factorizable());
    let p_nonfact = build_row_normalized_12hop_probabilities(&g, &cfg_nonfact).unwrap();
    assert!((p_nonfact.values().iter().sum::<f64>() - 1.0).abs() < 1e-12);
}

#[test]
fn test_empirical_weights_lockstep_coarse_partition_and_empty_boundaries() {
    let n = 40usize;
    let mut edges: Vec<(u32, u32)> = (1..=25u32).map(|v| (0, v)).collect();
    for u in 1..39u32 {
        edges.push((u, u + 1));
    }
    edges.extend([(1, 10), (5, 20), (15, 30), (2, 12), (4, 18)]);
    let g = Graph::<()>::from_unweighted_edges(n, &edges, false, false).unwrap();

    for &coarse_cap in &[0usize, 3, 10_000] {
        let cfg_base = RowNormalized12HopConfig::new()
            .with_w2(0.5)
            .with_max_2hop_per_node(Some(24))
            .with_degree_beta(0.3)
            .with_twohop_weighting(TwoHopWeightingMode::EmpiricalRandomWalk)
            .with_hop2_budget(Hop2Budget::Capped { alpha: 0.4 })
            .with_seed(77);
        let cfg_split = cfg_base
            .clone()
            .with_coarse_max_2hop_per_node(Some(coarse_cap));

        let aff_base = RowNormalized12HopAffinities::from_graph_with_config(&g, &cfg_base).unwrap();
        let aff_split =
            RowNormalized12HopAffinities::from_graph_with_config(&g, &cfg_split).unwrap();

        let k = aff_split.coarse_2hop_len().unwrap();
        let w_split = aff_split.weights_2hop().unwrap();
        assert_eq!(w_split.len(), aff_split.num_undirected_2hop());
        assert!(w_split.iter().all(|&w| w.is_finite() && w > 0.0));

        // Full expanded CSR probabilities MUST match unsplit build_Inner identically (proving
        // lockstep permutation of weights_2hop with u2/v2).
        assert_probs_close(
            &aff_split.to_sparse_probabilities().unwrap(),
            &aff_base.to_sparse_probabilities().unwrap(),
            1e-13,
        );

        // Coarse subset expanded CSR probabilities must match independent build over coarse slice.
        let p_coarse = aff_split.to_coarse_sparse_probabilities().unwrap();
        let coarse_sp = crate::knn::Sparse12HopPairs::from_pairs(
            aff_split.u1().to_vec(),
            aff_split.v1().to_vec(),
            aff_split.u2()[..k].to_vec(),
            aff_split.v2()[..k].to_vec(),
        )
        .unwrap();
        let aff_ref_coarse = RowNormalized12HopAffinities::build_inner(
            n,
            coarse_sp,
            Some(w_split[..k].to_vec()),
            0.5,
            0.3,
            None,
            Hop2Budget::Capped { alpha: 0.4 },
            true,
        )
        .unwrap();
        assert_probs_close(
            &p_coarse,
            &aff_ref_coarse.to_sparse_probabilities().unwrap(),
            1e-13,
        );
    }

    // Empty / singleton / w2 == 0.0 boundaries under EmpiricalRandomWalk
    let empty = Graph::<()>::from_unweighted_edges(0, &[], false, false).unwrap();
    let cfg_e = RowNormalized12HopConfig::new()
        .with_twohop_weighting(TwoHopWeightingMode::EmpiricalRandomWalk);
    let aff_e = RowNormalized12HopAffinities::from_graph_with_config(&empty, &cfg_e).unwrap();
    assert_eq!(aff_e.weights_2hop(), Some(&[][..]));

    let single = Graph::<()>::from_unweighted_edges(1, &[], false, false).unwrap();
    let aff_s = RowNormalized12HopAffinities::from_graph_with_config(&single, &cfg_e).unwrap();
    assert_eq!(aff_s.weights_2hop(), Some(&[][..]));

    let (sp_w0, w_w0) = extract_factorized_pairs_with_weighting(
        &g,
        0.0,
        Some(8),
        TwoHopSamplingMode::TwoStepRandomWalk,
        None,
        TwoHopWeightingMode::EmpiricalRandomWalk,
        42,
    )
    .unwrap();
    assert_eq!(sp_w0.num_2hop(), 0);
    assert_eq!(w_w0, Some(Vec::new()));
}
